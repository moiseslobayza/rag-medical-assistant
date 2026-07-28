from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from experiments.semantic_reranking.contracts import (
    DependencyVersions,
    GTERerankerConfiguration,
    RerankerConfiguration,
    RerankerMeasurements,
    RerankerReport,
    RerankerSmokeRun,
    SnapshotFileIntegrity,
)
from experiments.semantic_reranking.gte import (
    GTE_BACKEND,
    GTE_BATCH_SIZE,
    GTE_CODE_FILES,
    GTE_CODE_FILE_SHA256,
    GTE_CODE_REPOSITORY,
    GTE_CODE_REVISION,
    GTE_DEVICE,
    GTE_DTYPE,
    GTE_MAX_LENGTH,
    GTE_MODEL_FILES,
    GTE_MODEL_FILE_SHA256,
    GTE_MODEL_NAME,
    GTE_MODEL_REVISION,
    GTE_OFFLINE_PREFLIGHT_REQUESTS,
    GTE_SCORE_TRANSFORM,
    GTEOfflinePreflightError,
    GTECrossEncoderScorer,
    VerifiedSnapshot,
    _expected_cached_file,
    _isolated_execution_cache,
    _load_gte_cross_encoder,
    _offline_loading_environment,
    _read_pinned_remote_tree,
    _resolve_offline_cached_file,
    _resolve_pinned_snapshot,
    _run_offline_preflight,
    _telemetry_disabled_environment,
    _validate_code_revision_contract,
    _validate_shared_cache_root,
    _verify_remote_python_manifest,
    _verify_snapshot,
)
from experiments.semantic_reranking.huggingface import ProcessMemorySnapshot
from experiments.semantic_reranking.smoke import (
    SMOKE_MODE,
    SMOKE_PAIRS,
    run_reranker_smoke,
    save_reranker_smoke_run,
)
from scripts.run_semantic_reranking import main


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VERSIONS = DependencyVersions(
    python="3.12.13",
    sentence_transformers="5.6.1",
    transformers="5.14.1",
    torch="2.13.0",
    huggingface_hub="1.25.1",
    numpy="2.4.1",
    tokenizers="0.22.2",
    safetensors="0.8.0",
)
OFFLINE_VARIABLES = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "DO_NOT_TRACK": "1",
}


class SequenceClock:
    def __init__(self, values: list[float]) -> None:
        self.values = iter(values)

    def __call__(self) -> float:
        return next(self.values)


class SequenceMemoryReader:
    def __init__(self, samples: list[ProcessMemorySnapshot]) -> None:
        self.samples = iter(samples)

    def __call__(self) -> ProcessMemorySnapshot:
        return next(self.samples)


class Identity:
    pass


class FakeAttention:
    def __init__(self, *, uses_xformers: bool = False) -> None:
        self.use_memory_efficient_attention = uses_xformers


class FakeInnerModel:
    def __init__(
        self,
        *,
        dtype: str = "torch.float32",
        device: str = "cpu",
        num_labels: int = 1,
        unpad_inputs: bool = False,
        use_memory_efficient_attention: bool = False,
        module_uses_xformers: bool = False,
    ) -> None:
        self.dtype = dtype
        self.device = device
        self.config = SimpleNamespace(
            num_labels=num_labels,
            unpad_inputs=unpad_inputs,
            use_memory_efficient_attention=(
                use_memory_efficient_attention
            ),
        )
        self._modules = [
            FakeAttention(uses_xformers=module_uses_xformers)
        ]

    def modules(self):
        return iter(self._modules)


class FakeCrossEncoder:
    def __init__(
        self,
        responses: Sequence[object],
        *,
        backend: str = "torch",
        dtype: str = "torch.float32",
        device: str = "cpu",
        num_labels: int = 1,
        unpad_inputs: bool = False,
        use_memory_efficient_attention: bool = False,
        module_uses_xformers: bool = False,
        activation: object | None = None,
    ) -> None:
        self.backend = backend
        self.device = device
        self.num_labels = num_labels
        self.activation_fn = activation if activation is not None else Identity()
        self.model = FakeInnerModel(
            dtype=dtype,
            device=device,
            num_labels=num_labels,
            unpad_inputs=unpad_inputs,
            use_memory_efficient_attention=(
                use_memory_efficient_attention
            ),
            module_uses_xformers=module_uses_xformers,
        )
        self.responses = iter(responses)
        self.calls: list[dict[str, object]] = []

    @property
    def config(self) -> object:
        return self.model.config

    def get_backend(self) -> str:
        return self.backend

    def predict(self, sentences, **kwargs):
        self.calls.append({"sentences": list(sentences), **kwargs})
        return next(self.responses)


def _verified_snapshot(
    *,
    repository: str,
    revision: str,
    allowed_files: Sequence[str],
    expected_sha256: Mapping[str, str],
    size_offset: int,
    snapshot_path: Path | None = None,
) -> VerifiedSnapshot:
    files = tuple(
        SnapshotFileIntegrity(
            path=relative_path,
            sha256=expected_sha256[relative_path],
            size_bytes=size_offset + index,
        )
        for index, relative_path in enumerate(allowed_files, start=1)
    )
    return VerifiedSnapshot(
        repository=repository,
        revision=revision,
        path=snapshot_path or Path("unused") / revision,
        allowed_files=tuple(allowed_files),
        files=files,
        size_bytes=sum(file.size_bytes for file in files),
    )


def _offline_remote_tree(**kwargs: object) -> tuple[str, ...]:
    if kwargs["repository"] == GTE_CODE_REPOSITORY:
        return (*GTE_CODE_FILES, "README.md")
    return ("README.md",)


def _hub_snapshot_path(
    cache_root: Path,
    repository: str,
    revision: str,
) -> Path:
    return (
        cache_root
        / ("models--" + repository.replace("/", "--"))
        / "snapshots"
        / revision
    )


def _build_adapter(
    *,
    responses: Sequence[object] = (),
    model: FakeCrossEncoder | None = None,
    clock_values: list[float] | None = None,
    memory_samples: list[ProcessMemorySnapshot] | None = None,
    batch_size: int = GTE_BATCH_SIZE,
    xformers_present: bool = False,
    events: list[str] | None = None,
    captured_environment: dict[str, str | None] | None = None,
    captured_prefetch_environment: dict[str, str | None] | None = None,
) -> tuple[
    GTECrossEncoderScorer,
    FakeCrossEncoder,
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    resolver_calls: list[dict[str, object]] = []
    verifier_calls: list[dict[str, object]] = []
    factory_calls: list[dict[str, object]] = []
    fake_model = model or FakeCrossEncoder(responses)

    def remote_tree_reader(**kwargs: object) -> tuple[str, ...]:
        repository = str(kwargs["repository"])
        if events is not None:
            events.append(f"tree:{repository}")
        if captured_prefetch_environment is not None:
            captured_prefetch_environment.update(
                {
                    name: os.environ.get(name)
                    for name in (
                        "HF_HUB_DISABLE_TELEMETRY",
                        "DO_NOT_TRACK",
                        "HF_HUB_OFFLINE",
                    )
                }
            )
        if repository == GTE_CODE_REPOSITORY:
            return (*GTE_CODE_FILES, "README.md")
        return ("README.md",)

    def resolver(**kwargs: object) -> Path:
        resolver_calls.append(kwargs)
        if events is not None:
            events.append(f"resolve:{kwargs['repository']}")
        return _hub_snapshot_path(
            Path(kwargs["cache_root"]),
            str(kwargs["repository"]),
            str(kwargs["revision"]),
        )

    def verifier(**kwargs: object) -> VerifiedSnapshot:
        verifier_calls.append(kwargs)
        repository = str(kwargs["repository"])
        if events is not None:
            events.append(f"verify:{repository}")
        if repository == GTE_MODEL_NAME:
            return _verified_snapshot(
                repository=GTE_MODEL_NAME,
                revision=GTE_MODEL_REVISION,
                allowed_files=GTE_MODEL_FILES,
                expected_sha256=GTE_MODEL_FILE_SHA256,
                size_offset=10,
                snapshot_path=Path(kwargs["snapshot_path"]),
            )
        return _verified_snapshot(
            repository=GTE_CODE_REPOSITORY,
            revision=GTE_CODE_REVISION,
            allowed_files=GTE_CODE_FILES,
            expected_sha256=GTE_CODE_FILE_SHA256,
            size_offset=20,
            snapshot_path=Path(kwargs["snapshot_path"]),
        )

    def factory(**kwargs: object) -> FakeCrossEncoder:
        factory_calls.append(kwargs)
        if events is not None:
            events.append("factory")
        if captured_environment is not None:
            captured_environment.update(
                {name: os.environ.get(name) for name in OFFLINE_VARIABLES}
            )
        return fake_model

    def validate_activation(candidate: object) -> None:
        if not isinstance(
            getattr(candidate, "activation_fn", None),
            Identity,
        ):
            raise ValueError(
                "CrossEncoder did not retain torch.nn.Identity activation."
            )

    @contextmanager
    def isolated_execution_cache():
        with tempfile.TemporaryDirectory(
            prefix="rag-gte-test-cache-"
        ) as directory:
            test_cache_root = Path(directory).resolve()
            _seed_preflight_cache(test_cache_root)
            previous = os.environ.get("HF_MODULES_CACHE")
            os.environ["HF_MODULES_CACHE"] = str(
                test_cache_root / "modules"
            )
            try:
                if events is not None:
                    events.append("cache")
                yield test_cache_root
            finally:
                if previous is None:
                    os.environ.pop("HF_MODULES_CACHE", None)
                else:
                    os.environ["HF_MODULES_CACHE"] = previous

    preflight_started = False

    def cache_file_resolver(**kwargs: object) -> Path | None:
        nonlocal preflight_started
        if not preflight_started:
            preflight_started = True
            if events is not None:
                events.append("preflight")
        candidate = _expected_cached_file(
            cache_root=Path(kwargs["cache_root"]),
            repository=str(kwargs["repository"]),
            revision=str(kwargs["revision"]),
            filename=str(kwargs["filename"]),
        )
        return candidate if candidate.is_file() else None

    samples = memory_samples or [
        ProcessMemorySnapshot(100, 110),
        ProcessMemorySnapshot(200, 220),
        *[
            ProcessMemorySnapshot(210 + index, 230 + index)
            for index in range(len(responses))
        ],
    ]
    adapter = GTECrossEncoderScorer(
        batch_size=batch_size,
        snapshot_resolver=resolver,
        snapshot_verifier=verifier,
        remote_tree_reader=remote_tree_reader,
        cross_encoder_factory=factory,
        activation_validator=validate_activation,
        execution_cache_factory=isolated_execution_cache,
        cache_file_resolver=cache_file_resolver,
        preflight_hash_reader=_pinned_preflight_hash,
        clock=SequenceClock(clock_values or [10.0, 12.0]),
        memory_reader=SequenceMemoryReader(samples),
        version_reader=lambda: VERSIONS,
        thread_reader=lambda: 6,
        xformers_presence_reader=lambda: xformers_present,
    )
    return (
        adapter,
        fake_model,
        resolver_calls,
        verifier_calls,
        factory_calls,
    )


def _write_fake_snapshot(
    root: Path,
    *,
    revision: str,
    files: Sequence[str],
) -> tuple[Path, dict[str, str]]:
    snapshot = root / revision
    hashes: dict[str, str] = {}
    for index, relative_path in enumerate(files, start=1):
        path = snapshot / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        content = f"offline-{relative_path}-{index}\n".encode()
        path.write_bytes(content)
        hashes[relative_path] = hashlib.sha256(content).hexdigest()
    return snapshot, hashes


def _seed_preflight_cache(
    cache_root: Path,
    *,
    code_revision: str = GTE_CODE_REVISION,
) -> None:
    seeded: set[tuple[str, str, str]] = set()
    for request in GTE_OFFLINE_PREFLIGHT_REQUESTS:
        revision = (
            code_revision
            if request.repository == GTE_CODE_REPOSITORY
            else request.revision
        )
        key = (request.repository, revision, request.filename)
        if key in seeded:
            continue
        seeded.add(key)
        path = _expected_cached_file(
            cache_root=cache_root,
            repository=request.repository,
            revision=revision,
            filename=request.filename,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"offline:{key}\n".encode())


def _pinned_preflight_hash(path: Path) -> str:
    if "models--Alibaba-NLP--new-impl" in path.parts:
        return GTE_CODE_FILE_SHA256[path.name]
    return GTE_MODEL_FILE_SHA256[path.name]


def _seeded_cache_file_resolver(**kwargs: object) -> Path | None:
    candidate = _expected_cached_file(
        cache_root=Path(kwargs["cache_root"]),
        repository=str(kwargs["repository"]),
        revision=str(kwargs["revision"]),
        filename=str(kwargs["filename"]),
    )
    return candidate if candidate.is_file() else None


def test_gte_pins_exact_repositories_revisions_allowlists_and_hashes() -> None:
    assert GTE_MODEL_NAME == "Alibaba-NLP/gte-multilingual-reranker-base"
    assert GTE_MODEL_REVISION == (
        "8215cf04918ba6f7b6a62bb44238ce2953d8831c"
    )
    assert GTE_CODE_REPOSITORY == "Alibaba-NLP/new-impl"
    assert GTE_CODE_REVISION == (
        "40ced75c3017eb27626c9d4ea981bde21a2662f4"
    )
    assert re.fullmatch(r"[0-9a-f]{40}", GTE_MODEL_REVISION)
    assert re.fullmatch(r"[0-9a-f]{40}", GTE_CODE_REVISION)
    assert GTE_MODEL_FILES == (
        "model.safetensors",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    )
    assert GTE_CODE_FILES == ("configuration.py", "modeling.py")
    assert dict(GTE_MODEL_FILE_SHA256) == {
        "model.safetensors": (
            "10ebaa49322dd7e01a13a91c49810939e3f91f231aceaa47fdf0cab3083954f6"
        ),
        "config.json": (
            "995730781d157e147c13ccdfe0eb20a0875c486b6c4de8c97f0bbd845549dbc0"
        ),
        "tokenizer.json": (
            "d6f76fe13d42f80dcee0cb86a1aeb5f14f8909bb8a8782f7a4a4ad76697ef164"
        ),
        "tokenizer_config.json": (
            "6f00514620aff01ba8b7291b2394e98daca5be264cb743805232d9ae27494b2a"
        ),
        "special_tokens_map.json": (
            "8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835"
        ),
    }
    assert dict(GTE_CODE_FILE_SHA256) == {
        "configuration.py": (
            "3411088045ffb8a9a0aa9936eae275896b39983a2ee5b08f091b44e6289e4fe4"
        ),
        "modeling.py": (
            "374670b416fcc82f081c9cd28b5fd61c2bd91bbe18eb4798fcc48a81f9c250a0"
        ),
    }
    assert set(GTE_MODEL_FILE_SHA256) == set(GTE_MODEL_FILES)
    assert set(GTE_CODE_FILE_SHA256) == set(GTE_CODE_FILES)
    assert all(
        re.fullmatch(r"[0-9a-f]{64}", digest)
        for digest in (
            *GTE_MODEL_FILE_SHA256.values(),
            *GTE_CODE_FILE_SHA256.values(),
        )
    )


def test_default_snapshot_resolver_uses_only_exact_sha_and_allowlist(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    snapshot_download = Mock(return_value=str(tmp_path / GTE_MODEL_REVISION))
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=snapshot_download),
    )

    resolved = _resolve_pinned_snapshot(
        repository=GTE_MODEL_NAME,
        revision=GTE_MODEL_REVISION,
        allowed_files=GTE_MODEL_FILES,
        cache_root=tmp_path,
    )

    assert resolved == tmp_path / GTE_MODEL_REVISION
    snapshot_download.assert_called_once_with(
        repo_id=GTE_MODEL_NAME,
        revision=GTE_MODEL_REVISION,
        cache_dir=str(tmp_path),
        allow_patterns=list(GTE_MODEL_FILES),
    )


def test_default_offline_cache_resolver_uses_exact_repo_sha_and_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cached = _expected_cached_file(
        cache_root=tmp_path,
        repository=GTE_CODE_REPOSITORY,
        revision=GTE_CODE_REVISION,
        filename="configuration.py",
    )
    try_to_load = Mock(return_value=str(cached))
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(try_to_load_from_cache=try_to_load),
    )

    resolved = _resolve_offline_cached_file(
        repository=GTE_CODE_REPOSITORY,
        filename="configuration.py",
        revision=GTE_CODE_REVISION,
        cache_root=tmp_path,
    )

    assert resolved == cached
    try_to_load.assert_called_once_with(
        repo_id=GTE_CODE_REPOSITORY,
        filename="configuration.py",
        revision=GTE_CODE_REVISION,
        cache_dir=str(tmp_path),
        repo_type="model",
    )


def test_preflight_contract_contains_only_pinned_allowed_files() -> None:
    requests = GTE_OFFLINE_PREFLIGHT_REQUESTS

    assert {
        (request.repository, request.filename)
        for request in requests
    } == {
        *[
            (GTE_MODEL_NAME, filename)
            for filename in GTE_MODEL_FILES
        ],
        *[
            (GTE_CODE_REPOSITORY, filename)
            for filename in GTE_CODE_FILES
        ],
    }
    assert all(
        request.revision
        in {GTE_MODEL_REVISION, GTE_CODE_REVISION}
        and request.revision not in {"", "main"}
        and re.fullmatch(r"[0-9a-f]{40}", request.revision)
        for request in requests
    )
    assert {
        request.stage for request in requests
    } == {"processor", "config", "model"}


def test_offline_preflight_accepts_both_exact_commits_in_one_cache(
    tmp_path: Path,
) -> None:
    _seed_preflight_cache(tmp_path)
    calls: list[dict[str, object]] = []

    def resolver(**kwargs: object) -> Path | None:
        calls.append(kwargs)
        candidate = _expected_cached_file(
            cache_root=Path(kwargs["cache_root"]),
            repository=str(kwargs["repository"]),
            revision=str(kwargs["revision"]),
            filename=str(kwargs["filename"]),
        )
        return candidate if candidate.is_file() else None

    resolved_root = _run_offline_preflight(
        cache_root=tmp_path,
        cache_file_resolver=resolver,
        hash_reader=_pinned_preflight_hash,
    )

    assert resolved_root == tmp_path.resolve()
    assert len(calls) == len(GTE_OFFLINE_PREFLIGHT_REQUESTS)
    assert all(
        call["cache_root"] == tmp_path.resolve()
        for call in calls
    )
    assert {
        (call["repository"], call["filename"], call["revision"])
        for call in calls
    } == {
        *[
            (GTE_MODEL_NAME, filename, GTE_MODEL_REVISION)
            for filename in GTE_MODEL_FILES
        ],
        *[
            (
                GTE_CODE_REPOSITORY,
                filename,
                GTE_CODE_REVISION,
            )
            for filename in GTE_CODE_FILES
        ],
    }


def test_offline_preflight_uses_hugging_face_local_cache_api(
    tmp_path: Path,
) -> None:
    _seed_preflight_cache(tmp_path)

    assert _run_offline_preflight(
        cache_root=tmp_path,
        hash_reader=_pinned_preflight_hash,
    ) == tmp_path.resolve()


def test_offline_preflight_rejects_code_cached_under_wrong_revision(
    tmp_path: Path,
) -> None:
    wrong_revision = "a" * 40
    _seed_preflight_cache(tmp_path, code_revision=wrong_revision)

    def wrong_revision_resolver(**kwargs: object) -> Path | None:
        revision = (
            wrong_revision
            if kwargs["repository"] == GTE_CODE_REPOSITORY
            else str(kwargs["revision"])
        )
        candidate = _expected_cached_file(
            cache_root=Path(kwargs["cache_root"]),
            repository=str(kwargs["repository"]),
            revision=revision,
            filename=str(kwargs["filename"]),
        )
        return candidate if candidate.is_file() else None

    with pytest.raises(
        GTEOfflinePreflightError,
        match="cache_location_mismatch",
    ) as captured:
        _run_offline_preflight(
            cache_root=tmp_path,
            cache_file_resolver=wrong_revision_resolver,
            hash_reader=_pinned_preflight_hash,
        )

    error = captured.value
    assert error.stage == "processor"
    assert error.repository == GTE_CODE_REPOSITORY
    assert error.filename == "configuration.py"
    assert error.revision == GTE_CODE_REVISION
    assert error.cache_root == tmp_path.resolve()
    assert str(tmp_path.parent) not in str(error)


def test_missing_processor_code_revision_fails_closed() -> None:
    cache_root = Path("isolated-cache")

    with pytest.raises(
        GTEOfflinePreflightError,
        match="code_revision_missing_or_mismatched",
    ) as captured:
        _validate_code_revision_contract(
            cache_root=cache_root,
            processor_kwargs={},
            config_kwargs={"code_revision": GTE_CODE_REVISION},
            model_kwargs={"code_revision": GTE_CODE_REVISION},
        )

    assert captured.value.stage == "processor"
    assert captured.value.repository == GTE_CODE_REPOSITORY
    assert captured.value.filename == "configuration.py"
    assert captured.value.revision == "<empty>"


def test_different_preflight_and_cross_encoder_caches_fail_closed(
    tmp_path: Path,
) -> None:
    preflight_root = tmp_path / "prefetch"
    cross_encoder_root = tmp_path / "cross-encoder"
    preflight_root.mkdir()
    cross_encoder_root.mkdir()

    with pytest.raises(
        GTEOfflinePreflightError,
        match="cache_root_mismatch",
    ) as captured:
        _validate_shared_cache_root(
            preflight_cache_root=preflight_root,
            cross_encoder_cache_root=cross_encoder_root,
        )

    assert captured.value.stage == "processor"
    assert captured.value.cache_root == cross_encoder_root.resolve()


def test_default_remote_tree_reader_uses_only_the_exact_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entries = [
        SimpleNamespace(path="configuration.py"),
        SimpleNamespace(path="README.md"),
    ]
    list_repo_tree = Mock(return_value=entries)
    api = SimpleNamespace(list_repo_tree=list_repo_tree)
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(HfApi=Mock(return_value=api)),
    )

    paths = _read_pinned_remote_tree(
        repository=GTE_CODE_REPOSITORY,
        revision=GTE_CODE_REVISION,
    )

    assert paths == ("configuration.py", "README.md")
    list_repo_tree.assert_called_once_with(
        repo_id=GTE_CODE_REPOSITORY,
        revision=GTE_CODE_REVISION,
        recursive=True,
    )


@pytest.mark.parametrize(
    ("repository", "allowed_python", "remote_files", "message"),
    [
        (
            GTE_MODEL_NAME,
            (),
            ("README.md", "nested/rogue.py"),
            "unexpected remote Python",
        ),
        (
            GTE_CODE_REPOSITORY,
            GTE_CODE_FILES,
            ("configuration.py", "modeling.py", "extra.py"),
            "unexpected remote Python",
        ),
        (
            GTE_CODE_REPOSITORY,
            GTE_CODE_FILES,
            ("configuration.py", "README.md"),
            "missing required remote Python",
        ),
        (
            GTE_CODE_REPOSITORY,
            GTE_CODE_FILES,
            ("configuration.py", "configuration.py", "modeling.py"),
            "duplicate paths",
        ),
        (
            GTE_CODE_REPOSITORY,
            GTE_CODE_FILES,
            ("configuration.py", "../modeling.py"),
            "invalid path",
        ),
    ],
)
def test_remote_tree_manifest_fails_closed_before_download(
    repository: str,
    allowed_python: tuple[str, ...],
    remote_files: tuple[str, ...],
    message: str,
) -> None:
    revision = (
        GTE_MODEL_REVISION
        if repository == GTE_MODEL_NAME
        else GTE_CODE_REVISION
    )

    with pytest.raises((ValueError, FileNotFoundError), match=message):
        _verify_remote_python_manifest(
            repository=repository,
            revision=revision,
            remote_files=remote_files,
            allowed_python_files=allowed_python,
        )


def test_unexpected_remote_python_prevents_download_and_execution() -> None:
    resolver = Mock(name="snapshot_resolver")
    factory = Mock(name="cross_encoder_factory")

    with pytest.raises(ValueError, match="unexpected remote Python"):
        GTECrossEncoderScorer(
            remote_tree_reader=lambda **_: ("rogue.py",),
            snapshot_resolver=resolver,
            cross_encoder_factory=factory,
        )

    resolver.assert_not_called()
    factory.assert_not_called()


def test_snapshot_verifier_hashes_every_allowed_file(
    tmp_path: Path,
) -> None:
    snapshot, expected = _write_fake_snapshot(
        tmp_path,
        revision=GTE_CODE_REVISION,
        files=GTE_CODE_FILES,
    )

    verified = _verify_snapshot(
        repository=GTE_CODE_REPOSITORY,
        revision=GTE_CODE_REVISION,
        snapshot_path=snapshot,
        allowed_files=GTE_CODE_FILES,
        expected_sha256=expected,
        allowed_python_files=GTE_CODE_FILES,
    )

    assert verified.allowed_files == GTE_CODE_FILES
    assert {
        file.path: file.sha256 for file in verified.files
    } == expected
    assert verified.size_bytes == sum(
        (snapshot / relative_path).stat().st_size
        for relative_path in GTE_CODE_FILES
    )


@pytest.mark.parametrize(
    ("repository", "revision", "allowed_files", "missing_file"),
    [
        *[
            (
                GTE_MODEL_NAME,
                GTE_MODEL_REVISION,
                GTE_MODEL_FILES,
                relative_path,
            )
            for relative_path in GTE_MODEL_FILES
        ],
        *[
            (
                GTE_CODE_REPOSITORY,
                GTE_CODE_REVISION,
                GTE_CODE_FILES,
                relative_path,
            )
            for relative_path in GTE_CODE_FILES
        ],
    ],
)
def test_snapshot_verifier_rejects_each_missing_file(
    tmp_path: Path,
    repository: str,
    revision: str,
    allowed_files: tuple[str, ...],
    missing_file: str,
) -> None:
    snapshot, expected = _write_fake_snapshot(
        tmp_path,
        revision=revision,
        files=allowed_files,
    )
    (snapshot / missing_file).unlink()

    with pytest.raises(FileNotFoundError, match=re.escape(missing_file)):
        _verify_snapshot(
            repository=repository,
            revision=revision,
            snapshot_path=snapshot,
            allowed_files=allowed_files,
            expected_sha256=expected,
            allowed_python_files=(
                GTE_CODE_FILES
                if repository == GTE_CODE_REPOSITORY
                else ()
            ),
        )


@pytest.mark.parametrize(
    ("repository", "revision", "allowed_files", "altered_file"),
    [
        *[
            (
                GTE_MODEL_NAME,
                GTE_MODEL_REVISION,
                GTE_MODEL_FILES,
                relative_path,
            )
            for relative_path in GTE_MODEL_FILES
        ],
        *[
            (
                GTE_CODE_REPOSITORY,
                GTE_CODE_REVISION,
                GTE_CODE_FILES,
                relative_path,
            )
            for relative_path in GTE_CODE_FILES
        ],
    ],
)
def test_snapshot_verifier_rejects_each_hash_mismatch(
    tmp_path: Path,
    repository: str,
    revision: str,
    allowed_files: tuple[str, ...],
    altered_file: str,
) -> None:
    snapshot, expected = _write_fake_snapshot(
        tmp_path,
        revision=revision,
        files=allowed_files,
    )
    (snapshot / altered_file).write_bytes(b"tampered")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _verify_snapshot(
            repository=repository,
            revision=revision,
            snapshot_path=snapshot,
            allowed_files=allowed_files,
            expected_sha256=expected,
            allowed_python_files=(
                GTE_CODE_FILES
                if repository == GTE_CODE_REPOSITORY
                else ()
            ),
        )


@pytest.mark.parametrize(
    ("repository", "revision", "allowed_files", "allowed_python"),
    [
        (GTE_MODEL_NAME, GTE_MODEL_REVISION, GTE_MODEL_FILES, ()),
        (
            GTE_CODE_REPOSITORY,
            GTE_CODE_REVISION,
            GTE_CODE_FILES,
            GTE_CODE_FILES,
        ),
    ],
)
def test_snapshot_verifier_rejects_unexpected_remote_python_recursively(
    tmp_path: Path,
    repository: str,
    revision: str,
    allowed_files: tuple[str, ...],
    allowed_python: tuple[str, ...],
) -> None:
    snapshot, expected = _write_fake_snapshot(
        tmp_path,
        revision=revision,
        files=allowed_files,
    )
    rogue = snapshot / "nested" / "rogue.PY"
    rogue.parent.mkdir()
    rogue.write_text("raise RuntimeError\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unexpected remote Python"):
        _verify_snapshot(
            repository=repository,
            revision=revision,
            snapshot_path=snapshot,
            allowed_files=allowed_files,
            expected_sha256=expected,
            allowed_python_files=allowed_python,
        )


def test_snapshot_verifier_rejects_unattested_commit_directory(
    tmp_path: Path,
) -> None:
    snapshot, expected = _write_fake_snapshot(
        tmp_path,
        revision="main",
        files=GTE_CODE_FILES,
    )

    with pytest.raises(ValueError, match="does not attest commit"):
        _verify_snapshot(
            repository=GTE_CODE_REPOSITORY,
            revision=GTE_CODE_REVISION,
            snapshot_path=snapshot,
            allowed_files=GTE_CODE_FILES,
            expected_sha256=expected,
            allowed_python_files=GTE_CODE_FILES,
        )


def test_snapshot_verifier_requires_exact_manifest_coverage(
    tmp_path: Path,
) -> None:
    snapshot, expected = _write_fake_snapshot(
        tmp_path,
        revision=GTE_CODE_REVISION,
        files=GTE_CODE_FILES,
    )
    expected.pop(GTE_CODE_FILES[-1])

    with pytest.raises(ValueError, match="does not exactly cover"):
        _verify_snapshot(
            repository=GTE_CODE_REPOSITORY,
            revision=GTE_CODE_REVISION,
            snapshot_path=snapshot,
            allowed_files=GTE_CODE_FILES,
            expected_sha256=expected,
            allowed_python_files=GTE_CODE_FILES,
        )


@pytest.mark.parametrize(
    ("override", "value", "message"),
    [
        ("model_name", "another/model", "model_name"),
        ("revision", "main", "revision"),
        ("revision", "0" * 40, "revision"),
        ("revision", None, "revision"),
        ("code_repository", "another/code", "code_repository"),
        ("code_revision", "main", "code_revision"),
        ("code_revision", "0" * 40, "code_revision"),
        ("code_revision", None, "code_revision"),
        ("device", "cuda", "device"),
        ("backend", "onnx", "backend"),
        ("dtype", "float16", "dtype"),
        ("max_length", 8192, "max_length"),
        ("batch_size", 0, "batch_size"),
    ],
)
def test_invalid_gte_configuration_fails_before_hub_or_remote_code(
    override: str,
    value: object,
    message: str,
) -> None:
    resolver = Mock(name="snapshot_resolver")
    factory = Mock(name="cross_encoder_factory")
    arguments: dict[str, object] = {
        "snapshot_resolver": resolver,
        "cross_encoder_factory": factory,
        override: value,
    }

    with pytest.raises(ValueError, match=message):
        GTECrossEncoderScorer(**arguments)

    resolver.assert_not_called()
    factory.assert_not_called()


def test_verification_failure_prevents_remote_code_factory() -> None:
    factory = Mock(name="cross_encoder_factory")

    def fail_verification(**_: object) -> VerifiedSnapshot:
        raise ValueError("SHA-256 mismatch")

    @contextmanager
    def execution_cache():
        with tempfile.TemporaryDirectory(
            prefix="rag-gte-test-cache-"
        ) as directory:
            cache_root = Path(directory).resolve()
            _seed_preflight_cache(cache_root)
            yield cache_root

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        GTECrossEncoderScorer(
            snapshot_resolver=lambda **kwargs: _hub_snapshot_path(
                Path(kwargs["cache_root"]),
                str(kwargs["repository"]),
                str(kwargs["revision"]),
            ),
            snapshot_verifier=fail_verification,
            remote_tree_reader=_offline_remote_tree,
            execution_cache_factory=execution_cache,
            cache_file_resolver=_seeded_cache_file_resolver,
            preflight_hash_reader=_pinned_preflight_hash,
            cross_encoder_factory=factory,
        )

    factory.assert_not_called()


def test_preflight_failure_prevents_cross_encoder_loading(
    tmp_path: Path,
) -> None:
    cache_root = (tmp_path / "shared-cache").resolve()
    cache_root.mkdir()
    factory = Mock(name="cross_encoder_factory")

    @contextmanager
    def execution_cache():
        yield cache_root

    def resolver(**kwargs: object) -> Path:
        return _hub_snapshot_path(
            Path(kwargs["cache_root"]),
            str(kwargs["repository"]),
            str(kwargs["revision"]),
        )

    def verifier(**kwargs: object) -> VerifiedSnapshot:
        return _verified_snapshot(
            repository=str(kwargs["repository"]),
            revision=str(kwargs["revision"]),
            allowed_files=tuple(kwargs["allowed_files"]),
            expected_sha256=kwargs["expected_sha256"],
            size_offset=1,
            snapshot_path=Path(kwargs["snapshot_path"]),
        )

    with pytest.raises(
        GTEOfflinePreflightError,
        match="file_not_cached",
    ):
        GTECrossEncoderScorer(
            snapshot_resolver=resolver,
            snapshot_verifier=verifier,
            remote_tree_reader=_offline_remote_tree,
            execution_cache_factory=execution_cache,
            cache_file_resolver=lambda **_: None,
            cross_encoder_factory=factory,
        )

    factory.assert_not_called()


def test_snapshot_download_from_different_cache_blocks_loading(
    tmp_path: Path,
) -> None:
    cache_root = (tmp_path / "execution-cache").resolve()
    other_cache = (tmp_path / "prefetch-cache").resolve()
    cache_root.mkdir()
    other_cache.mkdir()
    verifier = Mock(name="snapshot_verifier")
    factory = Mock(name="cross_encoder_factory")

    @contextmanager
    def execution_cache():
        yield cache_root

    def wrong_cache_resolver(**kwargs: object) -> Path:
        return _hub_snapshot_path(
            other_cache,
            str(kwargs["repository"]),
            str(kwargs["revision"]),
        )

    with pytest.raises(
        GTEOfflinePreflightError,
        match="snapshot_cache_root_mismatch",
    ) as captured:
        GTECrossEncoderScorer(
            snapshot_resolver=wrong_cache_resolver,
            snapshot_verifier=verifier,
            remote_tree_reader=_offline_remote_tree,
            execution_cache_factory=execution_cache,
            cross_encoder_factory=factory,
        )

    error = captured.value
    assert error.stage == "processor"
    assert error.repository == GTE_MODEL_NAME
    assert error.revision == GTE_MODEL_REVISION
    assert error.cache_root == cache_root
    verifier.assert_not_called()
    factory.assert_not_called()


def test_scorer_does_not_allow_preflight_orchestrator_replacement() -> None:
    parameters = inspect.signature(GTECrossEncoderScorer).parameters

    assert "preflight_runner" not in parameters


def test_adapter_precaches_verifies_then_loads_with_offline_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in OFFLINE_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "previous")
    events: list[str] = []
    captured_environment: dict[str, str | None] = {}
    captured_prefetch_environment: dict[str, str | None] = {}

    adapter, _, resolver_calls, verifier_calls, factory_calls = _build_adapter(
        events=events,
        captured_environment=captured_environment,
        captured_prefetch_environment=captured_prefetch_environment,
        xformers_present=True,
    )
    report = adapter.report()
    shared_cache_root = Path(
        resolver_calls[0]["cache_root"]
    ).resolve()

    assert resolver_calls == [
        {
            "repository": GTE_MODEL_NAME,
            "revision": GTE_MODEL_REVISION,
            "allowed_files": GTE_MODEL_FILES,
            "cache_root": shared_cache_root,
        },
        {
            "repository": GTE_CODE_REPOSITORY,
            "revision": GTE_CODE_REVISION,
            "allowed_files": GTE_CODE_FILES,
            "cache_root": shared_cache_root,
        },
    ]
    assert [call["repository"] for call in verifier_calls] == [
        GTE_MODEL_NAME,
        GTE_CODE_REPOSITORY,
    ]
    assert events == [
        "cache",
        f"tree:{GTE_MODEL_NAME}",
        f"tree:{GTE_CODE_REPOSITORY}",
        f"resolve:{GTE_MODEL_NAME}",
        f"resolve:{GTE_CODE_REPOSITORY}",
        "preflight",
        f"verify:{GTE_MODEL_NAME}",
        f"verify:{GTE_CODE_REPOSITORY}",
        "factory",
    ]
    assert factory_calls == [
        {
            "model_name": GTE_MODEL_NAME,
            "revision": GTE_MODEL_REVISION,
            "code_revision": GTE_CODE_REVISION,
            "cache_root": shared_cache_root,
            "device": "cpu",
            "backend": "torch",
            "dtype": "float32",
            "max_length": 512,
        }
    ]
    assert captured_prefetch_environment == {
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "DO_NOT_TRACK": "1",
        "HF_HUB_OFFLINE": None,
    }
    assert captured_environment == OFFLINE_VARIABLES
    assert os.environ["TRANSFORMERS_OFFLINE"] == "previous"
    for name in OFFLINE_VARIABLES:
        if name != "TRANSFORMERS_OFFLINE":
            assert name not in os.environ

    configuration = report.configuration
    assert isinstance(configuration, GTERerankerConfiguration)
    assert configuration.model_repository == GTE_MODEL_NAME
    assert configuration.model_revision == GTE_MODEL_REVISION
    assert configuration.code_repository == GTE_CODE_REPOSITORY
    assert configuration.code_revision == GTE_CODE_REVISION
    assert configuration.model_remote_python_files == ()
    assert configuration.code_remote_python_files == tuple(
        sorted(GTE_CODE_FILES)
    )
    assert configuration.model_allowed_files == GTE_MODEL_FILES
    assert configuration.code_allowed_files == GTE_CODE_FILES
    assert {
        file.path: file.sha256 for file in configuration.model_files
    } == dict(GTE_MODEL_FILE_SHA256)
    assert {
        file.path: file.sha256 for file in configuration.code_files
    } == dict(GTE_CODE_FILE_SHA256)
    assert configuration.runtime_snapshot_bytes == (
        configuration.model_snapshot_bytes
        + configuration.code_snapshot_bytes
    )
    assert configuration.trust_remote_code is True
    assert configuration.local_files_only is True
    assert configuration.offline_mode is True
    assert configuration.telemetry_disabled is True
    assert configuration.dynamic_module_cache_isolated is True
    assert configuration.shared_execution_cache is True
    assert configuration.offline_preflight_passed is True
    assert configuration.score_transform == GTE_SCORE_TRANSFORM
    assert configuration.device == "cpu"
    assert configuration.backend == "torch"
    assert configuration.dtype == "float32"
    assert configuration.max_length == 512
    assert configuration.batch_size == 8
    assert configuration.num_labels == 1
    assert configuration.unpad_inputs is False
    assert configuration.use_memory_efficient_attention is False
    assert configuration.xformers_present is True
    assert configuration.xformers_used is False
    assert configuration.dependency_versions == VERSIONS
    assert report.measurements.model_load_seconds == pytest.approx(2.0)
    assert report.measurements.rss_before_load_bytes == 100
    assert report.measurements.rss_after_load_bytes == 200
    assert report.measurements.approximate_peak_rss_bytes == 220


def test_offline_environment_is_restored_when_factory_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in OFFLINE_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "original")

    def factory(**_: object):
        assert {
            name: os.environ.get(name) for name in OFFLINE_VARIABLES
        } == OFFLINE_VARIABLES
        raise RuntimeError("factory failed")

    @contextmanager
    def execution_cache():
        with tempfile.TemporaryDirectory(
            prefix="rag-gte-test-cache-"
        ) as directory:
            cache_root = Path(directory).resolve()
            _seed_preflight_cache(cache_root)
            yield cache_root

    def cache_file_resolver(**kwargs: object) -> Path | None:
        candidate = _expected_cached_file(
            cache_root=Path(kwargs["cache_root"]),
            repository=str(kwargs["repository"]),
            revision=str(kwargs["revision"]),
            filename=str(kwargs["filename"]),
        )
        return candidate if candidate.is_file() else None

    with pytest.raises(RuntimeError, match="factory failed"):
        GTECrossEncoderScorer(
            snapshot_resolver=lambda **kwargs: _hub_snapshot_path(
                Path(kwargs["cache_root"]),
                str(kwargs["repository"]),
                str(kwargs["revision"]),
            ),
            snapshot_verifier=lambda **kwargs: _verified_snapshot(
                repository=str(kwargs["repository"]),
                revision=str(kwargs["revision"]),
                allowed_files=tuple(kwargs["allowed_files"]),
                expected_sha256=kwargs["expected_sha256"],
                size_offset=1,
            ),
            remote_tree_reader=_offline_remote_tree,
            execution_cache_factory=execution_cache,
            cache_file_resolver=cache_file_resolver,
            preflight_hash_reader=_pinned_preflight_hash,
            cross_encoder_factory=factory,
            clock=lambda: 1.0,
            memory_reader=lambda: ProcessMemorySnapshot(1, 1),
        )

    assert os.environ["HF_HUB_OFFLINE"] == "original"
    for name in OFFLINE_VARIABLES:
        if name != "HF_HUB_OFFLINE":
            assert name not in os.environ


def test_environment_guards_patch_already_imported_hub_constants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constants = SimpleNamespace(
        HF_HUB_DISABLE_TELEMETRY=False,
        HF_HUB_OFFLINE=False,
    )
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub.constants",
        constants,
    )
    monkeypatch.delenv("HF_HUB_DISABLE_TELEMETRY", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    with _telemetry_disabled_environment():
        assert constants.HF_HUB_DISABLE_TELEMETRY is True
        with _offline_loading_environment():
            assert constants.HF_HUB_OFFLINE is True
        assert constants.HF_HUB_OFFLINE is False

    assert constants.HF_HUB_DISABLE_TELEMETRY is False
    assert "HF_HUB_DISABLE_TELEMETRY" not in os.environ
    assert "HF_HUB_OFFLINE" not in os.environ


def test_execution_cache_displaces_preexisting_tampered_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_cache = "preexisting-tampered-cache"
    tampered_root = SimpleNamespace(marker="tampered-root")
    tampered_code = SimpleNamespace(marker="tampered-code")
    transformers_utils = SimpleNamespace(
        HF_MODULES_CACHE=original_cache
    )
    dynamic_utils = SimpleNamespace(HF_MODULES_CACHE=original_cache)
    monkeypatch.setenv("HF_MODULES_CACHE", original_cache)
    monkeypatch.setitem(
        sys.modules,
        "transformers.utils",
        transformers_utils,
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers.dynamic_module_utils",
        dynamic_utils,
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers_modules",
        tampered_root,
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers_modules.Alibaba_NLP.tampered",
        tampered_code,
    )
    original_sys_path = list(sys.path)

    with _isolated_execution_cache() as isolated:
        module_cache = isolated / "modules"
        assert isolated.is_dir()
        assert os.environ["HF_MODULES_CACHE"] == str(module_cache)
        assert transformers_utils.HF_MODULES_CACHE == str(module_cache)
        assert dynamic_utils.HF_MODULES_CACHE == str(module_cache)
        assert "transformers_modules" not in sys.modules
        assert (
            "transformers_modules.Alibaba_NLP.tampered"
            not in sys.modules
        )
        sys.modules["transformers_modules.fresh"] = SimpleNamespace()
        sys.path.append(str(isolated))

    assert not isolated.exists()
    assert os.environ["HF_MODULES_CACHE"] == original_cache
    assert transformers_utils.HF_MODULES_CACHE == original_cache
    assert dynamic_utils.HF_MODULES_CACHE == original_cache
    assert sys.modules["transformers_modules"] is tampered_root
    assert (
        sys.modules["transformers_modules.Alibaba_NLP.tampered"]
        is tampered_code
    )
    assert "transformers_modules.fresh" not in sys.modules
    assert sys.path == original_sys_path


def test_default_loader_passes_dual_pin_identity_and_local_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    identity = Identity()
    fake_torch = SimpleNamespace(
        float32=object(),
        nn=SimpleNamespace(Identity=Mock(return_value=identity)),
    )
    model = FakeCrossEncoder([])
    cross_encoder = Mock(return_value=model)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(CrossEncoder=cross_encoder),
    )

    loaded = _load_gte_cross_encoder(
        model_name=GTE_MODEL_NAME,
        revision=GTE_MODEL_REVISION,
        code_revision=GTE_CODE_REVISION,
        cache_root=tmp_path,
        device=GTE_DEVICE,
        backend=GTE_BACKEND,
        dtype=GTE_DTYPE,
        max_length=GTE_MAX_LENGTH,
    )

    assert loaded is model
    cross_encoder.assert_called_once_with(
        GTE_MODEL_NAME,
        cache_folder=str(tmp_path),
        revision=GTE_MODEL_REVISION,
        device="cpu",
        backend="torch",
        max_length=512,
        local_files_only=True,
        trust_remote_code=True,
        activation_fn=identity,
        processor_kwargs={"code_revision": GTE_CODE_REVISION},
        config_kwargs={"code_revision": GTE_CODE_REVISION},
        model_kwargs={
            "code_revision": GTE_CODE_REVISION,
            "dtype": fake_torch.float32,
        },
    )


@pytest.mark.parametrize(
    ("model", "message"),
    [
        (FakeCrossEncoder([], backend="onnx"), "loaded backend"),
        (FakeCrossEncoder([], dtype="torch.float16"), "loaded dtype"),
        (FakeCrossEncoder([], device="cuda"), "loaded device"),
        (FakeCrossEncoder([], num_labels=2), "num_labels"),
        (FakeCrossEncoder([], unpad_inputs=True), "unpad_inputs=false"),
        (
            FakeCrossEncoder([], use_memory_efficient_attention=True),
            "use_memory_efficient_attention=false",
        ),
        (
            FakeCrossEncoder([], module_uses_xformers=True),
            "must not use xformers",
        ),
        (
            FakeCrossEncoder([], activation=SimpleNamespace()),
            "Identity activation",
        ),
    ],
)
def test_adapter_rejects_unsafe_or_unverifiable_loaded_state(
    model: FakeCrossEncoder,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        _build_adapter(model=model)


def test_adapter_rejects_identity_name_impostor() -> None:
    impostor_type = type("Identity", (), {})

    with pytest.raises(ValueError, match="Identity activation"):
        _build_adapter(
            model=FakeCrossEncoder([], activation=impostor_type())
        )


@pytest.mark.parametrize("invalid_modules", [None, "not-callable"])
def test_adapter_fails_when_xformers_usage_cannot_be_inspected(
    invalid_modules: object,
) -> None:
    model = FakeCrossEncoder([])
    model.model.modules = invalid_modules

    with pytest.raises(ValueError, match="cannot be inspected"):
        _build_adapter(model=model)


def test_adapter_rejects_non_boolean_xformers_usage_flag() -> None:
    model = FakeCrossEncoder([])
    model.model._modules[0].use_memory_efficient_attention = "enabled"

    with pytest.raises(ValueError, match="invalid xformers usage flag"):
        _build_adapter(model=model)


def test_adapter_scores_exact_pairs_as_raw_finite_vector() -> None:
    responses = [[1.25, -0.5, 0.0]]
    adapter, model, _, _, _ = _build_adapter(
        responses=responses,
        clock_values=[0.0, 2.0, 10.0, 11.5],
        memory_samples=[
            ProcessMemorySnapshot(100, 110),
            ProcessMemorySnapshot(200, 220),
            ProcessMemorySnapshot(230, 250),
        ],
    )
    pairs = [
        ("consulta", "documento A"),
        ("consulta", "documento B"),
        ("consulta", "documento C"),
    ]

    assert adapter.score(pairs) == [1.25, -0.5, 0.0]
    assert model.calls == [
        {
            "sentences": pairs,
            "batch_size": 8,
            "show_progress_bar": False,
            "apply_softmax": False,
            "convert_to_numpy": True,
        }
    ]
    measurements = adapter.report().measurements
    assert measurements.first_query_latency_seconds == pytest.approx(1.5)
    assert measurements.total_reranker_latency_seconds == pytest.approx(1.5)
    assert measurements.scored_query_count == 1
    assert measurements.scored_pair_count == 3
    assert measurements.approximate_peak_rss_bytes == 250


@pytest.mark.parametrize(
    ("response", "message"),
    [
        ([0.1], "score count"),
        ([0.1, 0.2, 0.3], "score count"),
        ([[0.1], [0.2]], "finite scalar"),
        ([0.1, float("nan")], "finite scalar"),
        ([0.1, float("inf")], "finite scalar"),
        ([0.1, float("-inf")], "finite scalar"),
        ([0.1, True], "finite scalar"),
        (0.5, "one score per input pair"),
    ],
)
def test_adapter_rejects_non_vector_misaligned_or_non_finite_scores(
    response: object,
    message: str,
) -> None:
    adapter, _, _, _, _ = _build_adapter(
        responses=[response],
        clock_values=[0.0, 1.0, 2.0, 3.0],
    )

    with pytest.raises(ValueError, match=message):
        adapter.score([("query", "one"), ("query", "two")])


def test_empty_pair_list_does_not_call_cross_encoder() -> None:
    adapter, model, _, _, _ = _build_adapter()

    assert adapter.score([]) == []
    assert model.calls == []


def test_smoke_run_scores_only_fixed_pairs_and_saves_metadata(
    tmp_path: Path,
) -> None:
    adapter, _, _, _, _ = _build_adapter(
        responses=[[0.9, 0.1, -0.2]],
        clock_values=[0.0, 1.0, 2.0, 2.5],
        memory_samples=[
            ProcessMemorySnapshot(10, 12),
            ProcessMemorySnapshot(20, 22),
            ProcessMemorySnapshot(23, 25),
        ],
    )

    run = run_reranker_smoke(
        scorer_name=GTE_MODEL_NAME,
        scorer=adapter,
    )
    output = tmp_path / "artifacts" / "gte-smoke.json"
    written = save_reranker_smoke_run(run, output)
    payload = json.loads(output.read_text(encoding="utf-8"))

    assert written == output
    assert run.mode == SMOKE_MODE
    assert run.pair_count == len(SMOKE_PAIRS)
    assert [
        (pair.query, pair.document) for pair in run.pairs
    ] == list(SMOKE_PAIRS)
    assert [pair.score for pair in run.pairs] == [0.9, 0.1, -0.2]
    assert isinstance(run.reranker, GTERerankerConfiguration)
    assert run.measurements.scored_query_count == 1
    assert run.measurements.scored_pair_count == 3
    assert payload["mode"] == "smoke_only"
    assert payload["reranker"]["code_revision"] == GTE_CODE_REVISION
    assert payload["reranker"]["score_transform"] == (
        "identity_raw_logit"
    )
    assert output.read_text(encoding="utf-8").endswith("\n")


def test_smoke_pairs_are_exact_valid_spanish_utf8() -> None:
    assert SMOKE_PAIRS == (
        (
            "¿Cómo puedo cambiar la fecha de mi turno?",
            "Para reprogramar un turno, solicitá una nueva fecha disponible.",
        ),
        (
            "¿Cómo puedo cambiar la fecha de mi turno?",
            "Para cancelar un turno, avisá que no vas a asistir.",
        ),
        (
            "¿Cómo puedo cambiar la fecha de mi turno?",
            "Los estudios deben presentarse el día de la consulta.",
        ),
    )
    assert all(
        "\ufffd" not in text
        for pair in SMOKE_PAIRS
        for text in pair
    )


def test_cli_gte_smoke_bypasses_dev_test_retrieval_and_normal_saver(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, object] = {}
    scorer = Mock(name="gte_scorer")
    fake_smoke = SimpleNamespace(pair_count=3)
    output = tmp_path / "gte-smoke.json"
    experiment_runner = Mock(
        side_effect=AssertionError("dev runner must not be called")
    )
    artifact_saver = Mock(
        side_effect=AssertionError("benchmark saver must not be called")
    )
    retriever_factory = Mock(
        side_effect=AssertionError("retrieval must not be called")
    )

    def scorer_factory(**kwargs: object):
        captured["scorer"] = kwargs
        return scorer

    def smoke_runner(**kwargs: object):
        captured["smoke_runner"] = kwargs
        return fake_smoke

    def smoke_saver(run: object, path: Path) -> Path:
        captured["smoke_saver"] = (run, path)
        return path

    exit_code = main(
        [
            "--scorer",
            "gte",
            "--smoke-only",
            "--dataset",
            "does-not-exist-dev.csv",
            "--knowledge-base",
            "does-not-exist-knowledge.csv",
            "--output",
            str(output),
        ],
        scorer_factory=scorer_factory,
        retriever_factory=retriever_factory,
        experiment_runner=experiment_runner,
        artifact_saver=artifact_saver,
        smoke_runner=smoke_runner,
        smoke_saver=smoke_saver,
    )

    assert exit_code == 0
    assert captured["scorer"] == {
        "model_name": GTE_MODEL_NAME,
        "revision": GTE_MODEL_REVISION,
        "device": "cpu",
        "backend": "torch",
        "dtype": "float32",
        "max_length": 512,
        "batch_size": 8,
        "code_repository": GTE_CODE_REPOSITORY,
        "code_revision": GTE_CODE_REVISION,
    }
    assert captured["smoke_runner"] == {
        "scorer_name": GTE_MODEL_NAME,
        "scorer": scorer,
    }
    assert captured["smoke_saver"] == (fake_smoke, output)
    experiment_runner.assert_not_called()
    artifact_saver.assert_not_called()
    retriever_factory.assert_not_called()
    terminal = capsys.readouterr().out
    assert "scorer=gte" in terminal
    assert f"revision={GTE_MODEL_REVISION}" in terminal


@pytest.mark.parametrize(
    ("model", "revision"),
    [
        (
            "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
            GTE_MODEL_REVISION,
        ),
        (GTE_MODEL_NAME, "1427fd652930e4ba29e8149678df786c240d8825"),
    ],
)
def test_cli_rejects_crossed_scorer_pins_before_factory(
    model: str,
    revision: str,
) -> None:
    scorer_factory = Mock(name="scorer_factory")

    with pytest.raises(SystemExit):
        main(
            [
                "--scorer",
                "gte",
                "--reranker-model",
                model,
                "--reranker-revision",
                revision,
                "--output",
                "unused.json",
            ],
            scorer_factory=scorer_factory,
        )

    scorer_factory.assert_not_called()


def test_importing_gte_adapter_does_not_load_ml_integrations() -> None:
    script = """
import importlib.abc
import sys

blocked = {
    "chromadb",
    "huggingface_hub",
    "sentence_transformers",
    "torch",
    "transformers",
    "xformers",
}

class BlockedImportFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] in blocked:
            raise AssertionError(f"unexpected integration import: {fullname}")
        return None

sys.meta_path.insert(0, BlockedImportFinder())
import experiments.semantic_reranking.gte as adapter

assert adapter.GTE_MODEL_REVISION
assert adapter.GTE_CODE_REVISION
assert not blocked.intersection(sys.modules)
"""
    environment = {
        **os.environ,
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }

    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
