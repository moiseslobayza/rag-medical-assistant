from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import statistics
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import ContextManager, Literal, Protocol

from .contracts import (
    GTERerankerConfiguration,
    QueryDocumentPair,
    RerankerMeasurements,
    RerankerReport,
    SnapshotFileIntegrity,
)
from .huggingface import (
    Clock,
    MemoryReader,
    ProcessMemorySnapshot,
    ThreadReader,
    VersionReader,
    _finite_duration,
    _loaded_backend,
    _loaded_dtype,
    _memory_value,
    _nearest_rank_p95,
    _read_cpu_threads,
    _read_dependency_versions,
    _read_process_memory,
    _score_values,
    _validate_positive_integer,
)


GTE_MODEL_NAME = "Alibaba-NLP/gte-multilingual-reranker-base"
GTE_MODEL_REVISION = "8215cf04918ba6f7b6a62bb44238ce2953d8831c"
GTE_CODE_REPOSITORY = "Alibaba-NLP/new-impl"
GTE_CODE_REVISION = "40ced75c3017eb27626c9d4ea981bde21a2662f4"
GTE_DEVICE = "cpu"
GTE_BACKEND = "torch"
GTE_DTYPE = "float32"
GTE_MAX_LENGTH = 512
GTE_BATCH_SIZE = 8
GTE_SCORE_TRANSFORM = "identity_raw_logit"
GTE_POSITION_IDS_LENGTH = 8192
GTE_POSITION_IDS_MODULE_PATH = "model.new.embeddings"
GTE_POSITION_IDS_STRATEGY = (
    "transformers_v5_nonpersistent_position_ids_reinitialization"
)
GTE_REMOTE_MODELING_MODULE = (
    "transformers_modules.Alibaba_hyphen_NLP.new_hyphen_impl."
    f"{GTE_CODE_REVISION}.modeling"
)
GTE_REMOTE_CONFIGURATION_MODULE = (
    "transformers_modules.Alibaba_hyphen_NLP.new_hyphen_impl."
    f"{GTE_CODE_REVISION}.configuration"
)

GTE_MODEL_FILES = (
    "model.safetensors",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)
GTE_CODE_FILES = (
    "configuration.py",
    "modeling.py",
)
GTE_MODEL_FILE_SHA256: Mapping[str, str] = MappingProxyType(
    {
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
)
GTE_CODE_FILE_SHA256: Mapping[str, str] = MappingProxyType(
    {
        "configuration.py": (
            "3411088045ffb8a9a0aa9936eae275896b39983a2ee5b08f091b44e6289e4fe4"
        ),
        "modeling.py": (
            "374670b416fcc82f081c9cd28b5fd61c2bd91bbe18eb4798fcc48a81f9c250a0"
        ),
    }
)

_IMMUTABLE_REVISION = re.compile(r"^[0-9a-f]{40}$")
_TELEMETRY_ENVIRONMENT = MappingProxyType(
    {
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "DO_NOT_TRACK": "1",
    }
)
_OFFLINE_ENVIRONMENT = MappingProxyType(
    {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "DO_NOT_TRACK": "1",
    }
)


class GTECrossEncoderModel(Protocol):
    activation_fn: object
    device: object
    model: object
    num_labels: int

    def get_backend(self) -> str: ...

    def predict(
        self,
        sentences: Sequence[QueryDocumentPair],
        *,
        batch_size: int,
        show_progress_bar: bool,
        apply_softmax: bool,
        convert_to_numpy: bool,
    ) -> object: ...


@dataclass(frozen=True)
class VerifiedSnapshot:
    repository: str
    revision: str
    path: Path
    allowed_files: tuple[str, ...]
    files: tuple[SnapshotFileIntegrity, ...]
    size_bytes: int


SnapshotResolver = Callable[..., Path]
SnapshotVerifier = Callable[..., VerifiedSnapshot]
RemoteTreeReader = Callable[..., Sequence[str]]
CrossEncoderFactory = Callable[..., GTECrossEncoderModel]
XFormersPresenceReader = Callable[[], bool]
ActivationValidator = Callable[[object], None]
ExecutionCacheFactory = Callable[[], ContextManager[Path]]
OfflineCacheFileResolver = Callable[..., Path | None]
PreflightHashReader = Callable[[Path], str]
PreflightStage = Literal["processor", "config", "model"]


@dataclass(frozen=True)
class OfflineCacheRequest:
    stage: PreflightStage
    repository: str
    filename: str
    revision: str
    expected_sha256: str


@dataclass(frozen=True)
class GTEPositionIdsIntegrity:
    validation_before: bool
    repair_required: bool
    repair_applied: bool
    validation_after: bool
    length: int
    dtype: str
    device: str
    module_path: str
    strategy: str


@dataclass(frozen=True)
class _GTEPositionIdsLocation:
    module: object
    buffer: object
    length: int
    values_valid: bool


class GTEOfflinePreflightError(RuntimeError):
    """Structured fail-closed error without exposing file contents."""

    def __init__(
        self,
        *,
        reason: str,
        stage: PreflightStage,
        repository: str,
        filename: str,
        revision: str,
        cache_root: Path,
    ) -> None:
        self.reason = reason
        self.stage = stage
        self.repository = repository
        self.filename = filename
        self.revision = revision
        self.cache_root = cache_root.resolve()
        safe_cache_root = f"<isolated-cache>/{self.cache_root.name}"
        super().__init__(
            "Pinned GTE offline preflight failed: "
            f"reason={reason}, stage={stage}, "
            f"repository={repository}, file={filename}, "
            f"revision={revision}, cache_root={safe_cache_root}."
        )


class GTEPositionIdsError(RuntimeError):
    """Fail-closed validation error without logging buffer contents."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(
            f"Pinned GTE position_ids validation failed: {reason}."
        )


GTE_OFFLINE_PREFLIGHT_REQUESTS = (
    OfflineCacheRequest(
        stage="processor",
        repository=GTE_MODEL_NAME,
        filename="tokenizer.json",
        revision=GTE_MODEL_REVISION,
        expected_sha256=GTE_MODEL_FILE_SHA256["tokenizer.json"],
    ),
    OfflineCacheRequest(
        stage="processor",
        repository=GTE_MODEL_NAME,
        filename="tokenizer_config.json",
        revision=GTE_MODEL_REVISION,
        expected_sha256=GTE_MODEL_FILE_SHA256["tokenizer_config.json"],
    ),
    OfflineCacheRequest(
        stage="processor",
        repository=GTE_MODEL_NAME,
        filename="special_tokens_map.json",
        revision=GTE_MODEL_REVISION,
        expected_sha256=GTE_MODEL_FILE_SHA256[
            "special_tokens_map.json"
        ],
    ),
    OfflineCacheRequest(
        stage="processor",
        repository=GTE_CODE_REPOSITORY,
        filename="configuration.py",
        revision=GTE_CODE_REVISION,
        expected_sha256=GTE_CODE_FILE_SHA256["configuration.py"],
    ),
    OfflineCacheRequest(
        stage="config",
        repository=GTE_MODEL_NAME,
        filename="config.json",
        revision=GTE_MODEL_REVISION,
        expected_sha256=GTE_MODEL_FILE_SHA256["config.json"],
    ),
    OfflineCacheRequest(
        stage="config",
        repository=GTE_CODE_REPOSITORY,
        filename="configuration.py",
        revision=GTE_CODE_REVISION,
        expected_sha256=GTE_CODE_FILE_SHA256["configuration.py"],
    ),
    OfflineCacheRequest(
        stage="model",
        repository=GTE_MODEL_NAME,
        filename="model.safetensors",
        revision=GTE_MODEL_REVISION,
        expected_sha256=GTE_MODEL_FILE_SHA256["model.safetensors"],
    ),
    OfflineCacheRequest(
        stage="model",
        repository=GTE_CODE_REPOSITORY,
        filename="modeling.py",
        revision=GTE_CODE_REVISION,
        expected_sha256=GTE_CODE_FILE_SHA256["modeling.py"],
    ),
)


def _read_pinned_remote_tree(
    *,
    repository: str,
    revision: str,
) -> tuple[str, ...]:
    from huggingface_hub import HfApi

    entries = HfApi().list_repo_tree(
        repo_id=repository,
        revision=revision,
        recursive=True,
    )
    paths: list[str] = []
    for entry in entries:
        path = getattr(entry, "path", None)
        if not isinstance(path, str):
            raise ValueError(
                f"Remote tree for {repository} returned an invalid entry."
            )
        paths.append(path)
    return tuple(paths)


def _verify_remote_python_manifest(
    *,
    repository: str,
    revision: str,
    remote_files: Sequence[str],
    allowed_python_files: Sequence[str],
) -> tuple[str, ...]:
    if not _IMMUTABLE_REVISION.fullmatch(revision):
        raise ValueError(
            f"Remote tree for {repository} requires an immutable commit SHA."
        )
    if isinstance(remote_files, (str, bytes)):
        raise ValueError(
            f"Remote tree for {repository} must be a sequence of paths."
        )

    paths = tuple(remote_files)
    if len(paths) != len(set(paths)):
        raise ValueError(
            f"Remote tree for {repository} contains duplicate paths."
        )
    for path in paths:
        if (
            not isinstance(path, str)
            or not path
            or "\\" in path
            or path.startswith("/")
            or ".." in Path(path).parts
        ):
            raise ValueError(
                f"Remote tree for {repository} contains an invalid path."
            )

    observed_python = tuple(
        sorted(
            path
            for path in paths
            if Path(path).suffix.casefold() == ".py"
        )
    )
    expected_python = tuple(sorted(allowed_python_files))
    if observed_python != expected_python:
        unexpected = sorted(set(observed_python) - set(expected_python))
        if unexpected:
            raise ValueError(
                f"Pinned remote tree for {repository} contains unexpected "
                f"remote Python: {unexpected[0]}."
            )
        missing = sorted(set(expected_python) - set(observed_python))
        raise FileNotFoundError(
            f"Pinned remote tree for {repository} is missing required "
            f"remote Python: {missing[0]}."
        )
    return observed_python


def _resolve_pinned_snapshot(
    *,
    repository: str,
    revision: str,
    allowed_files: Sequence[str],
    cache_root: Path,
) -> Path:
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=repository,
            revision=revision,
            cache_dir=str(cache_root),
            allow_patterns=list(allowed_files),
        )
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_snapshot(
    *,
    repository: str,
    revision: str,
    snapshot_path: Path,
    allowed_files: Sequence[str],
    expected_sha256: Mapping[str, str],
    allowed_python_files: Sequence[str],
) -> VerifiedSnapshot:
    allowed = tuple(allowed_files)
    expected_keys = set(expected_sha256)
    if len(allowed) != len(set(allowed)) or expected_keys != set(allowed):
        raise ValueError(
            f"SHA-256 manifest does not exactly cover the {repository} allowlist."
        )
    if not snapshot_path.is_dir():
        raise FileNotFoundError(
            f"Pinned snapshot directory is missing for {repository}: "
            f"{snapshot_path}"
        )
    if snapshot_path.name != revision:
        raise ValueError(
            f"Resolved snapshot for {repository} does not attest commit "
            f"{revision}: {snapshot_path.name}."
        )

    missing = [
        relative_path
        for relative_path in allowed
        if not (snapshot_path / relative_path).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Pinned snapshot for {repository} is missing required file: "
            f"{missing[0]}."
        )

    observed_python = {
        path.relative_to(snapshot_path).as_posix()
        for path in snapshot_path.rglob("*")
        if path.is_file() and path.suffix.casefold() == ".py"
    }
    expected_python = set(allowed_python_files)
    unexpected_python = sorted(observed_python - expected_python)
    if unexpected_python:
        raise ValueError(
            f"Pinned snapshot for {repository} contains unexpected remote "
            f"Python: {unexpected_python[0]}."
        )
    missing_python = sorted(expected_python - observed_python)
    if missing_python:
        raise FileNotFoundError(
            f"Pinned snapshot for {repository} is missing required remote "
            f"Python: {missing_python[0]}."
        )

    verified_files: list[SnapshotFileIntegrity] = []
    for relative_path in allowed:
        file_path = snapshot_path / relative_path
        actual_sha256 = _sha256_file(file_path)
        expected = expected_sha256[relative_path]
        if actual_sha256 != expected:
            raise ValueError(
                f"SHA-256 mismatch for {repository}/{relative_path}: "
                f"expected {expected}, got {actual_sha256}."
            )
        verified_files.append(
            SnapshotFileIntegrity(
                path=relative_path,
                sha256=actual_sha256,
                size_bytes=file_path.stat().st_size,
            )
        )

    files = tuple(verified_files)
    return VerifiedSnapshot(
        repository=repository,
        revision=revision,
        path=snapshot_path,
        allowed_files=allowed,
        files=files,
        size_bytes=sum(file.size_bytes for file in files),
    )


def _validate_verified_snapshot(
    snapshot: VerifiedSnapshot,
    *,
    repository: str,
    revision: str,
    allowed_files: Sequence[str],
    expected_sha256: Mapping[str, str],
) -> None:
    if (
        snapshot.repository != repository
        or snapshot.revision != revision
        or snapshot.allowed_files != tuple(allowed_files)
        or tuple(file.path for file in snapshot.files) != tuple(allowed_files)
        or snapshot.size_bytes != sum(
            file.size_bytes for file in snapshot.files
        )
    ):
        raise ValueError(
            f"Verified snapshot metadata is inconsistent for {repository}."
        )
    for file in snapshot.files:
        if (
            file.sha256 != expected_sha256[file.path]
            or file.size_bytes < 0
        ):
            raise ValueError(
                f"Verified snapshot integrity is inconsistent for "
                f"{repository}/{file.path}."
            )


def _resolve_offline_cached_file(
    *,
    repository: str,
    filename: str,
    revision: str,
    cache_root: Path,
) -> Path | None:
    from huggingface_hub import try_to_load_from_cache

    cached = try_to_load_from_cache(
        repo_id=repository,
        filename=filename,
        revision=revision,
        cache_dir=str(cache_root),
        repo_type="model",
    )
    return Path(cached) if isinstance(cached, str) else None


def _expected_cached_file(
    *,
    cache_root: Path,
    repository: str,
    revision: str,
    filename: str,
) -> Path:
    return (
        _expected_cached_snapshot(
            cache_root=cache_root,
            repository=repository,
            revision=revision,
        )
        / filename
    ).absolute()


def _expected_cached_snapshot(
    *,
    cache_root: Path,
    repository: str,
    revision: str,
) -> Path:
    repository_directory = "models--" + repository.replace("/", "--")
    return (
        cache_root
        / repository_directory
        / "snapshots"
        / revision
    ).absolute()


def _validate_resolved_snapshot_cache(
    *,
    cache_root: Path,
    snapshot_path: Path,
    stage: PreflightStage,
    repository: str,
    filename: str,
    revision: str,
) -> None:
    expected = _expected_cached_snapshot(
        cache_root=cache_root,
        repository=repository,
        revision=revision,
    )
    if snapshot_path.absolute() != expected:
        raise GTEOfflinePreflightError(
            reason="snapshot_cache_root_mismatch",
            stage=stage,
            repository=repository,
            filename=filename,
            revision=revision,
            cache_root=cache_root,
        )


def _run_offline_preflight(
    *,
    cache_root: Path,
    cache_file_resolver: OfflineCacheFileResolver | None = None,
    hash_reader: PreflightHashReader = _sha256_file,
    requests: Sequence[
        OfflineCacheRequest
    ] = GTE_OFFLINE_PREFLIGHT_REQUESTS,
) -> Path:
    root = cache_root.resolve()
    resolve_cached_file = (
        cache_file_resolver or _resolve_offline_cached_file
    )
    if not root.is_dir():
        request = requests[0]
        raise GTEOfflinePreflightError(
            reason="cache_root_missing",
            stage=request.stage,
            repository=request.repository,
            filename=request.filename,
            revision=request.revision,
            cache_root=root,
        )

    expected_revisions = {
        GTE_MODEL_NAME: GTE_MODEL_REVISION,
        GTE_CODE_REPOSITORY: GTE_CODE_REVISION,
    }
    for request in requests:
        expected_revision = expected_revisions.get(request.repository)
        if (
            expected_revision is None
            or request.revision != expected_revision
            or not _IMMUTABLE_REVISION.fullmatch(request.revision)
        ):
            raise GTEOfflinePreflightError(
                reason="untrusted_repository_or_revision",
                stage=request.stage,
                repository=request.repository,
                filename=request.filename,
                revision=request.revision,
                cache_root=root,
            )
        try:
            cached_file = resolve_cached_file(
                repository=request.repository,
                filename=request.filename,
                revision=request.revision,
                cache_root=root,
            )
        except Exception as error:
            raise GTEOfflinePreflightError(
                reason="local_cache_resolution_failed",
                stage=request.stage,
                repository=request.repository,
                filename=request.filename,
                revision=request.revision,
                cache_root=root,
            ) from error

        expected_path = _expected_cached_file(
            cache_root=root,
            repository=request.repository,
            revision=request.revision,
            filename=request.filename,
        )
        if cached_file is None:
            raise GTEOfflinePreflightError(
                reason="file_not_cached",
                stage=request.stage,
                repository=request.repository,
                filename=request.filename,
                revision=request.revision,
                cache_root=root,
            )
        observed_path = cached_file.absolute()
        if observed_path != expected_path or not observed_path.is_file():
            raise GTEOfflinePreflightError(
                reason="cache_location_mismatch",
                stage=request.stage,
                repository=request.repository,
                filename=request.filename,
                revision=request.revision,
                cache_root=root,
            )
        try:
            observed_sha256 = hash_reader(observed_path)
        except Exception as error:
            raise GTEOfflinePreflightError(
                reason="sha256_read_failed",
                stage=request.stage,
                repository=request.repository,
                filename=request.filename,
                revision=request.revision,
                cache_root=root,
            ) from error
        if observed_sha256 != request.expected_sha256:
            raise GTEOfflinePreflightError(
                reason="sha256_mismatch",
                stage=request.stage,
                repository=request.repository,
                filename=request.filename,
                revision=request.revision,
                cache_root=root,
            )
    return root


def _validate_shared_cache_root(
    *,
    preflight_cache_root: Path,
    cross_encoder_cache_root: Path,
) -> Path:
    preflight_root = preflight_cache_root.resolve()
    cross_encoder_root = cross_encoder_cache_root.resolve()
    if preflight_root != cross_encoder_root:
        raise GTEOfflinePreflightError(
            reason="cache_root_mismatch",
            stage="processor",
            repository=GTE_CODE_REPOSITORY,
            filename="configuration.py",
            revision=GTE_CODE_REVISION,
            cache_root=cross_encoder_root,
        )
    return cross_encoder_root


def _validate_code_revision_contract(
    *,
    cache_root: Path,
    processor_kwargs: Mapping[str, object],
    config_kwargs: Mapping[str, object],
    model_kwargs: Mapping[str, object],
) -> None:
    contracts = (
        ("processor", "configuration.py", processor_kwargs),
        ("config", "configuration.py", config_kwargs),
        ("model", "modeling.py", model_kwargs),
    )
    for stage, filename, arguments in contracts:
        if arguments.get("code_revision") != GTE_CODE_REVISION:
            raise GTEOfflinePreflightError(
                reason="code_revision_missing_or_mismatched",
                stage=stage,
                repository=GTE_CODE_REPOSITORY,
                filename=filename,
                revision=str(arguments.get("code_revision") or "<empty>"),
                cache_root=cache_root,
            )


@contextmanager
def _offline_loading_environment() -> Iterator[None]:
    previous = {name: os.environ.get(name) for name in _OFFLINE_ENVIRONMENT}
    hub_constants = sys.modules.get("huggingface_hub.constants")
    previous_hub_offline = (
        getattr(hub_constants, "HF_HUB_OFFLINE")
        if hub_constants is not None
        and hasattr(hub_constants, "HF_HUB_OFFLINE")
        else None
    )
    os.environ.update(_OFFLINE_ENVIRONMENT)
    if previous_hub_offline is not None:
        setattr(hub_constants, "HF_HUB_OFFLINE", True)
    try:
        yield
    finally:
        if previous_hub_offline is not None:
            setattr(
                hub_constants,
                "HF_HUB_OFFLINE",
                previous_hub_offline,
            )
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@contextmanager
def _telemetry_disabled_environment() -> Iterator[None]:
    previous = {
        name: os.environ.get(name) for name in _TELEMETRY_ENVIRONMENT
    }
    hub_constants = sys.modules.get("huggingface_hub.constants")
    previous_hub_telemetry = (
        getattr(hub_constants, "HF_HUB_DISABLE_TELEMETRY")
        if hub_constants is not None
        and hasattr(hub_constants, "HF_HUB_DISABLE_TELEMETRY")
        else None
    )
    os.environ.update(_TELEMETRY_ENVIRONMENT)
    if previous_hub_telemetry is not None:
        setattr(hub_constants, "HF_HUB_DISABLE_TELEMETRY", True)
    try:
        yield
    finally:
        if previous_hub_telemetry is not None:
            setattr(
                hub_constants,
                "HF_HUB_DISABLE_TELEMETRY",
                previous_hub_telemetry,
            )
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@contextmanager
def _isolated_execution_cache() -> Iterator[Path]:
    """Share one fresh Hub cache while isolating dynamic remote modules."""

    previous_environment = os.environ.get("HF_MODULES_CACHE")
    previous_sys_path = list(sys.path)
    with tempfile.TemporaryDirectory(prefix="rag-gte-cache-") as directory:
        cache_path = Path(directory).resolve()
        module_cache_path = cache_path / "modules"
        displaced_modules = {
            name: module
            for name, module in tuple(sys.modules.items())
            if name == "transformers_modules"
            or name.startswith("transformers_modules.")
        }
        for name in displaced_modules:
            sys.modules.pop(name, None)

        patched_cache_attributes: list[tuple[object, object]] = []
        os.environ["HF_MODULES_CACHE"] = str(module_cache_path)
        for module_name in (
            "transformers.utils",
            "transformers.dynamic_module_utils",
        ):
            module = sys.modules.get(module_name)
            if module is not None and hasattr(module, "HF_MODULES_CACHE"):
                previous = getattr(module, "HF_MODULES_CACHE")
                patched_cache_attributes.append((module, previous))
                setattr(module, "HF_MODULES_CACHE", str(module_cache_path))
        try:
            yield cache_path
        finally:
            for name in tuple(sys.modules):
                if (
                    name == "transformers_modules"
                    or name.startswith("transformers_modules.")
                ):
                    sys.modules.pop(name, None)
            sys.modules.update(displaced_modules)
            sys.path[:] = previous_sys_path
            for module, previous in patched_cache_attributes:
                setattr(module, "HF_MODULES_CACHE", previous)
            if previous_environment is None:
                os.environ.pop("HF_MODULES_CACHE", None)
            else:
                os.environ["HF_MODULES_CACHE"] = previous_environment


def _load_gte_cross_encoder(
    *,
    model_name: str,
    revision: str,
    code_revision: str,
    cache_root: Path,
    device: str,
    backend: str,
    dtype: str,
    max_length: int,
) -> GTECrossEncoderModel:
    if dtype != GTE_DTYPE:
        raise ValueError(f"GTE dtype must be {GTE_DTYPE}.")
    processor_kwargs = {"code_revision": code_revision}
    config_kwargs = {"code_revision": code_revision}
    model_revision_kwargs = {"code_revision": code_revision}
    _validate_code_revision_contract(
        cache_root=cache_root,
        processor_kwargs=processor_kwargs,
        config_kwargs=config_kwargs,
        model_kwargs=model_revision_kwargs,
    )

    import torch
    from sentence_transformers import CrossEncoder

    model_kwargs = {
        **model_revision_kwargs,
        "dtype": torch.float32,
    }
    return CrossEncoder(
        model_name,
        cache_folder=str(cache_root),
        revision=revision,
        device=device,
        backend=backend,
        max_length=max_length,
        local_files_only=True,
        trust_remote_code=True,
        activation_fn=torch.nn.Identity(),
        processor_kwargs=processor_kwargs,
        config_kwargs=config_kwargs,
        model_kwargs=model_kwargs,
    )


def _loaded_device(model: object) -> str:
    value = getattr(model, "device", None)
    inner_model = getattr(model, "model", None)
    if value is None and inner_model is not None:
        value = getattr(inner_model, "device", None)
    if value is None and inner_model is not None:
        parameters = getattr(inner_model, "parameters", None)
        if callable(parameters):
            try:
                value = next(parameters()).device
            except StopIteration:
                value = None
    if value is None:
        raise ValueError("CrossEncoder did not expose its loaded device.")
    normalized = str(value).casefold()
    if normalized != "cpu" and not normalized.startswith("cpu:"):
        raise ValueError(
            f"CrossEncoder loaded device {value}, expected cpu."
        )
    return "cpu"


def _loaded_config(model: object) -> object:
    config = getattr(model, "config", None)
    if config is None:
        inner_model = getattr(model, "model", None)
        config = getattr(inner_model, "config", None)
    if config is None:
        raise ValueError("CrossEncoder did not expose its loaded config.")
    return config


def _transformers_major_version(version: str | None) -> int:
    if not isinstance(version, str):
        raise GTEPositionIdsError("transformers_version_missing")
    match = re.match(r"^\s*(\d+)(?:\.|$)", version)
    if match is None:
        raise GTEPositionIdsError("transformers_version_invalid")
    return int(match.group(1))


def _validate_position_ids_pins(
    *,
    model_name: str,
    revision: str,
    code_repository: str,
    code_revision: str,
) -> None:
    pinned = {
        "model": (model_name, GTE_MODEL_NAME),
        "model_revision": (revision, GTE_MODEL_REVISION),
        "code_repository": (code_repository, GTE_CODE_REPOSITORY),
        "code_revision": (code_revision, GTE_CODE_REVISION),
    }
    for label, (observed, expected) in pinned.items():
        if observed != expected:
            raise GTEPositionIdsError(f"{label}_pin_mismatch")


def _require_remote_class(
    candidate: object,
    *,
    class_name: str,
    module_name: str,
    reason: str,
) -> None:
    candidate_type = type(candidate)
    if (
        candidate_type.__name__ != class_name
        or candidate_type.__module__ != module_name
    ):
        raise GTEPositionIdsError(reason)


def _integer_torch_dtypes(torch: object) -> set[object]:
    names = (
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "int8",
        "int16",
        "int32",
        "int64",
    )
    return {
        value
        for name in names
        if (value := getattr(torch, name, None)) is not None
    }


def _locate_and_validate_gte_position_ids(
    cross_encoder: object,
) -> _GTEPositionIdsLocation:
    import torch

    model = getattr(cross_encoder, "model", None)
    _require_remote_class(
        model,
        class_name="NewForSequenceClassification",
        module_name=GTE_REMOTE_MODELING_MODULE,
        reason="sequence_classifier_class_mismatch",
    )
    config = getattr(model, "config", None)
    _require_remote_class(
        config,
        class_name="NewConfig",
        module_name=GTE_REMOTE_CONFIGURATION_MODULE,
        reason="config_class_mismatch",
    )
    if getattr(cross_encoder, "config", None) is not config:
        raise GTEPositionIdsError("cross_encoder_config_mismatch")
    if tuple(getattr(config, "architectures", ())) != (
        "NewForSequenceClassification",
    ):
        raise GTEPositionIdsError("config_architecture_mismatch")
    if getattr(config, "model_type", None) != "new":
        raise GTEPositionIdsError("config_model_type_mismatch")

    length = getattr(config, "max_position_embeddings", None)
    if (
        isinstance(length, bool)
        or not isinstance(length, int)
        or length <= 0
        or length != GTE_POSITION_IDS_LENGTH
    ):
        raise GTEPositionIdsError("max_position_embeddings_invalid")

    base_model = getattr(model, "new", None)
    _require_remote_class(
        base_model,
        class_name="NewModel",
        module_name=GTE_REMOTE_MODELING_MODULE,
        reason="base_model_class_mismatch",
    )
    direct_embeddings = getattr(base_model, "embeddings", None)
    _require_remote_class(
        direct_embeddings,
        class_name="NewEmbeddings",
        module_name=GTE_REMOTE_MODELING_MODULE,
        reason="embeddings_class_mismatch",
    )

    named_modules = getattr(model, "named_modules", None)
    if not callable(named_modules):
        raise GTEPositionIdsError("named_modules_unavailable")
    try:
        modules = tuple(named_modules(remove_duplicate=False))
    except Exception as error:
        raise GTEPositionIdsError("named_modules_invalid") from error
    embeddings_class = type(direct_embeddings)
    candidates = tuple(
        (path, module)
        for path, module in modules
        if type(module) is embeddings_class
    )
    if not candidates:
        raise GTEPositionIdsError("embeddings_candidate_missing")
    if len(candidates) != 1:
        raise GTEPositionIdsError("embeddings_candidates_multiple")
    module_path, embeddings = candidates[0]
    if (
        module_path != "new.embeddings"
        or embeddings is not direct_embeddings
    ):
        raise GTEPositionIdsError("embeddings_structural_path_mismatch")

    buffers = getattr(embeddings, "_buffers", None)
    if not isinstance(buffers, Mapping) or "position_ids" not in buffers:
        raise GTEPositionIdsError("position_ids_buffer_missing")
    buffer = buffers["position_ids"]
    if getattr(embeddings, "position_ids", None) is not buffer:
        raise GTEPositionIdsError("position_ids_buffer_alias_mismatch")
    non_persistent = getattr(
        embeddings,
        "_non_persistent_buffers_set",
        None,
    )
    if (
        not isinstance(non_persistent, set)
        or "position_ids" not in non_persistent
    ):
        raise GTEPositionIdsError("position_ids_buffer_is_persistent")
    if not isinstance(buffer, torch.Tensor):
        raise GTEPositionIdsError("position_ids_not_tensor")
    if buffer.ndim != 1:
        raise GTEPositionIdsError("position_ids_shape_invalid")
    if tuple(buffer.shape) != (length,):
        raise GTEPositionIdsError("position_ids_length_mismatch")
    if buffer.dtype not in _integer_torch_dtypes(torch):
        raise GTEPositionIdsError("position_ids_dtype_not_integer")
    if buffer.device.type == "meta":
        raise GTEPositionIdsError("position_ids_meta_device")
    if buffer.device.type != GTE_DEVICE:
        raise GTEPositionIdsError("position_ids_device_mismatch")

    expected = torch.arange(
        length,
        device=buffer.device,
        dtype=torch.long,
    )
    values_valid = torch.equal(buffer.to(dtype=torch.long), expected)
    return _GTEPositionIdsLocation(
        module=embeddings,
        buffer=buffer,
        length=length,
        values_valid=values_valid,
    )


def _validate_or_repair_gte_position_ids(
    cross_encoder: object,
    *,
    model_name: str,
    revision: str,
    code_repository: str,
    code_revision: str,
    transformers_version: str | None,
) -> GTEPositionIdsIntegrity:
    """Repair only the known Transformers v5 nonpersistent-buffer defect."""

    import torch

    _validate_position_ids_pins(
        model_name=model_name,
        revision=revision,
        code_repository=code_repository,
        code_revision=code_revision,
    )
    transformers_major = _transformers_major_version(
        transformers_version
    )
    before = _locate_and_validate_gte_position_ids(cross_encoder)
    repair_required = not before.values_valid
    repair_applied = False

    if repair_required:
        if transformers_major < 5:
            raise GTEPositionIdsError(
                "unexpected_position_ids_corruption_before_transformers_v5"
            )
        replacement = torch.arange(
            before.length,
            device=before.buffer.device,
            dtype=torch.long,
        )
        register_buffer = getattr(before.module, "register_buffer", None)
        if not callable(register_buffer):
            raise GTEPositionIdsError("position_ids_repair_unavailable")
        try:
            register_buffer(
                "position_ids",
                replacement,
                persistent=False,
            )
        except Exception as error:
            raise GTEPositionIdsError(
                "position_ids_repair_failed"
            ) from error
        repair_applied = True

    after = _locate_and_validate_gte_position_ids(cross_encoder)
    if not after.values_valid:
        raise GTEPositionIdsError(
            "position_ids_post_repair_validation_failed"
        )
    return GTEPositionIdsIntegrity(
        validation_before=before.values_valid,
        repair_required=repair_required,
        repair_applied=repair_applied,
        validation_after=after.values_valid,
        length=after.length,
        dtype=str(after.buffer.dtype),
        device=str(after.buffer.device),
        module_path=GTE_POSITION_IDS_MODULE_PATH,
        strategy=GTE_POSITION_IDS_STRATEGY,
    )


def _require_valid_gte_position_ids(
    cross_encoder: object,
    *,
    model_name: str,
    revision: str,
    code_repository: str,
    code_revision: str,
    transformers_version: str | None,
) -> None:
    _validate_position_ids_pins(
        model_name=model_name,
        revision=revision,
        code_repository=code_repository,
        code_revision=code_revision,
    )
    _transformers_major_version(transformers_version)
    location = _locate_and_validate_gte_position_ids(cross_encoder)
    if not location.values_valid:
        raise GTEPositionIdsError("position_ids_invalid_before_inference")


def _loaded_num_labels(model: object, config: object) -> int:
    value = getattr(model, "num_labels", None)
    if value is None:
        value = getattr(config, "num_labels", None)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("CrossEncoder did not expose a valid num_labels.")
    if value != 1:
        raise ValueError(
            f"CrossEncoder loaded num_labels={value}, expected 1."
        )
    return value


def _disabled_config_flag(config: object, name: str) -> bool:
    if not hasattr(config, name):
        raise ValueError(f"CrossEncoder config did not expose {name}.")
    value = getattr(config, name)
    if value is not False:
        raise ValueError(
            f"CrossEncoder config requires {name}=false, got {value!r}."
        )
    return value


def _identity_activation(model: object) -> None:
    import torch

    activation = getattr(model, "activation_fn", None)
    if not isinstance(activation, torch.nn.Identity):
        raise ValueError(
            "CrossEncoder did not retain torch.nn.Identity activation."
        )


def _read_xformers_presence() -> bool:
    if "xformers" in sys.modules:
        return True
    try:
        return importlib.util.find_spec("xformers") is not None
    except (ImportError, AttributeError, ValueError):
        return False


def _xformers_effectively_used(model: object) -> bool:
    inner_model = getattr(model, "model", None)
    modules = getattr(inner_model, "modules", None)
    if not callable(modules):
        raise ValueError(
            "CrossEncoder model modules cannot be inspected for xformers."
        )
    for module in modules():
        if not hasattr(module, "use_memory_efficient_attention"):
            continue
        value = getattr(module, "use_memory_efficient_attention")
        if not isinstance(value, bool):
            raise ValueError(
                "CrossEncoder exposed an invalid xformers usage flag."
            )
        if value:
            return True
    return False


def _validate_configuration(
    *,
    model_name: str,
    revision: str,
    code_repository: str,
    code_revision: str,
    device: str,
    backend: str,
    dtype: str,
    max_length: int,
    batch_size: int,
) -> None:
    fixed_values = {
        "model_name": (model_name, GTE_MODEL_NAME),
        "revision": (revision, GTE_MODEL_REVISION),
        "code_repository": (code_repository, GTE_CODE_REPOSITORY),
        "code_revision": (code_revision, GTE_CODE_REVISION),
        "device": (device, GTE_DEVICE),
        "backend": (backend, GTE_BACKEND),
        "dtype": (dtype, GTE_DTYPE),
    }
    for label, (actual, expected) in fixed_values.items():
        if actual != expected:
            raise ValueError(
                f"{label} must be the pinned GTE value: {expected}"
            )
    for label, value in (
        ("revision", revision),
        ("code_revision", code_revision),
    ):
        if not isinstance(value, str) or not _IMMUTABLE_REVISION.fullmatch(
            value
        ):
            raise ValueError(f"{label} must be an immutable 40-character SHA.")
    if max_length != GTE_MAX_LENGTH:
        raise ValueError(
            f"max_length must be the pinned GTE value: {GTE_MAX_LENGTH}"
        )
    _validate_positive_integer(batch_size, label="batch_size")


class GTECrossEncoderScorer:
    """Pinned GTE CPU adapter with verified external code provenance."""

    def __init__(
        self,
        *,
        model_name: str = GTE_MODEL_NAME,
        revision: str = GTE_MODEL_REVISION,
        code_repository: str = GTE_CODE_REPOSITORY,
        code_revision: str = GTE_CODE_REVISION,
        device: str = GTE_DEVICE,
        backend: str = GTE_BACKEND,
        dtype: str = GTE_DTYPE,
        max_length: int = GTE_MAX_LENGTH,
        batch_size: int = GTE_BATCH_SIZE,
        snapshot_resolver: SnapshotResolver | None = None,
        snapshot_verifier: SnapshotVerifier | None = None,
        remote_tree_reader: RemoteTreeReader | None = None,
        cross_encoder_factory: CrossEncoderFactory | None = None,
        activation_validator: ActivationValidator | None = None,
        execution_cache_factory: ExecutionCacheFactory | None = None,
        cache_file_resolver: OfflineCacheFileResolver | None = None,
        preflight_hash_reader: PreflightHashReader = _sha256_file,
        clock: Clock = time.perf_counter,
        memory_reader: MemoryReader | None = None,
        version_reader: VersionReader | None = None,
        thread_reader: ThreadReader | None = None,
        xformers_presence_reader: XFormersPresenceReader | None = None,
    ) -> None:
        _validate_configuration(
            model_name=model_name,
            revision=revision,
            code_repository=code_repository,
            code_revision=code_revision,
            device=device,
            backend=backend,
            dtype=dtype,
            max_length=max_length,
            batch_size=batch_size,
        )
        self.model_name = model_name
        self.revision = revision
        self.code_repository = code_repository
        self.code_revision = code_revision
        self.device = device
        self.backend = backend
        self.expected_dtype = dtype
        self.max_length = max_length
        self.batch_size = batch_size
        self._clock = clock
        self._memory_reader = memory_reader or _read_process_memory
        self._activation_validator = (
            activation_validator or _identity_activation
        )

        resolve_snapshot = snapshot_resolver or _resolve_pinned_snapshot
        verify_snapshot = snapshot_verifier or _verify_snapshot
        read_remote_tree = remote_tree_reader or _read_pinned_remote_tree
        create_execution_cache = (
            execution_cache_factory or _isolated_execution_cache
        )
        read_versions = version_reader or _read_dependency_versions
        with _telemetry_disabled_environment():
            with create_execution_cache() as requested_cache_root:
                cache_root = Path(requested_cache_root).resolve()
                model_remote_python = _verify_remote_python_manifest(
                    repository=model_name,
                    revision=revision,
                    remote_files=read_remote_tree(
                        repository=model_name,
                        revision=revision,
                    ),
                    allowed_python_files=(),
                )
                code_remote_python = _verify_remote_python_manifest(
                    repository=code_repository,
                    revision=code_revision,
                    remote_files=read_remote_tree(
                        repository=code_repository,
                        revision=code_revision,
                    ),
                    allowed_python_files=GTE_CODE_FILES,
                )
                model_path = Path(
                    resolve_snapshot(
                        repository=model_name,
                        revision=revision,
                        allowed_files=GTE_MODEL_FILES,
                        cache_root=cache_root,
                    )
                )
                code_path = Path(
                    resolve_snapshot(
                        repository=code_repository,
                        revision=code_revision,
                        allowed_files=GTE_CODE_FILES,
                        cache_root=cache_root,
                    )
                )
                _validate_resolved_snapshot_cache(
                    cache_root=cache_root,
                    snapshot_path=model_path,
                    stage="processor",
                    repository=model_name,
                    filename="tokenizer.json",
                    revision=revision,
                )
                _validate_resolved_snapshot_cache(
                    cache_root=cache_root,
                    snapshot_path=code_path,
                    stage="processor",
                    repository=code_repository,
                    filename="configuration.py",
                    revision=code_revision,
                )

                with _offline_loading_environment():
                    preflight_cache_root = _run_offline_preflight(
                        cache_root=cache_root,
                        cache_file_resolver=cache_file_resolver,
                        hash_reader=preflight_hash_reader,
                    )
                    shared_cache_root = _validate_shared_cache_root(
                        preflight_cache_root=preflight_cache_root,
                        cross_encoder_cache_root=cache_root,
                    )
                    model_snapshot = verify_snapshot(
                        repository=model_name,
                        revision=revision,
                        snapshot_path=model_path,
                        allowed_files=GTE_MODEL_FILES,
                        expected_sha256=GTE_MODEL_FILE_SHA256,
                        allowed_python_files=(),
                    )
                    _validate_verified_snapshot(
                        model_snapshot,
                        repository=model_name,
                        revision=revision,
                        allowed_files=GTE_MODEL_FILES,
                        expected_sha256=GTE_MODEL_FILE_SHA256,
                    )
                    code_snapshot = verify_snapshot(
                        repository=code_repository,
                        revision=code_revision,
                        snapshot_path=code_path,
                        allowed_files=GTE_CODE_FILES,
                        expected_sha256=GTE_CODE_FILE_SHA256,
                        allowed_python_files=GTE_CODE_FILES,
                    )
                    _validate_verified_snapshot(
                        code_snapshot,
                        repository=code_repository,
                        revision=code_revision,
                        allowed_files=GTE_CODE_FILES,
                        expected_sha256=GTE_CODE_FILE_SHA256,
                    )
                    self.model_snapshot = model_snapshot
                    self.code_snapshot = code_snapshot
                    self.model_remote_python = model_remote_python
                    self.code_remote_python = code_remote_python
                    before_load = self._sample_memory()
                    load_started = self._clock()
                    create_cross_encoder = (
                        cross_encoder_factory or _load_gte_cross_encoder
                    )
                    self.model = create_cross_encoder(
                        model_name=model_name,
                        revision=revision,
                        code_revision=code_revision,
                        cache_root=shared_cache_root,
                        device=device,
                        backend=backend,
                        dtype=dtype,
                        max_length=max_length,
                    )
                    dependency_versions = read_versions()
                    transformers_version = dependency_versions.transformers
                    self.position_ids_integrity = (
                        _validate_or_repair_gte_position_ids(
                            self.model,
                            model_name=model_name,
                            revision=revision,
                            code_repository=code_repository,
                            code_revision=code_revision,
                            transformers_version=transformers_version,
                        )
                    )
                    self.transformers_version = transformers_version
                    load_finished = self._clock()
        after_load = self._sample_memory()
        self.model_load_seconds = _finite_duration(
            load_finished - load_started,
            label="model_load_seconds",
        )
        self.rss_before_load_bytes = before_load.rss_bytes
        self.rss_after_load_bytes = after_load.rss_bytes
        self._peak_rss_bytes = max(
            (
                value
                for value in (
                    before_load.rss_bytes,
                    before_load.peak_rss_bytes,
                    after_load.rss_bytes,
                    after_load.peak_rss_bytes,
                )
                if value is not None
            ),
            default=None,
        )

        actual_backend = _loaded_backend(self.model)
        if actual_backend != backend:
            raise ValueError(
                f"CrossEncoder loaded backend {actual_backend}, "
                f"expected {backend}."
            )
        actual_dtype = _loaded_dtype(self.model)
        if actual_dtype != dtype:
            raise ValueError(
                f"CrossEncoder loaded dtype {actual_dtype}, expected {dtype}."
            )
        actual_device = _loaded_device(self.model)
        config = _loaded_config(self.model)
        num_labels = _loaded_num_labels(self.model, config)
        unpad_inputs = _disabled_config_flag(config, "unpad_inputs")
        use_memory_efficient_attention = _disabled_config_flag(
            config,
            "use_memory_efficient_attention",
        )
        self._activation_validator(self.model)

        read_xformers_presence = (
            xformers_presence_reader or _read_xformers_presence
        )
        xformers_present = read_xformers_presence()
        if not isinstance(xformers_present, bool):
            raise ValueError("xformers presence must be reported as a boolean.")
        xformers_used = _xformers_effectively_used(self.model)
        if xformers_used:
            raise ValueError("GTE must not use xformers in the CPU experiment.")

        self.actual_backend = actual_backend
        self.actual_dtype = actual_dtype
        self.actual_device = actual_device
        self.num_labels = num_labels
        self.unpad_inputs = unpad_inputs
        self.use_memory_efficient_attention = (
            use_memory_efficient_attention
        )
        self.xformers_present = xformers_present
        self.xformers_used = xformers_used

        self.dependency_versions = dependency_versions
        read_threads = thread_reader or _read_cpu_threads
        self.cpu_threads = _validate_positive_integer(
            read_threads(),
            label="cpu_threads",
        )
        self._latencies: list[float] = []
        self._scored_pair_count = 0

    def _sample_memory(self) -> ProcessMemorySnapshot:
        sample = self._memory_reader()
        return ProcessMemorySnapshot(
            rss_bytes=_memory_value(
                sample.rss_bytes,
                label="rss_bytes",
            ),
            peak_rss_bytes=_memory_value(
                sample.peak_rss_bytes,
                label="peak_rss_bytes",
            ),
        )

    def score(
        self,
        pairs: Sequence[QueryDocumentPair],
    ) -> Sequence[float]:
        ordered_pairs = list(pairs)
        if not ordered_pairs:
            return []
        _require_valid_gte_position_ids(
            self.model,
            model_name=self.model_name,
            revision=self.revision,
            code_repository=self.code_repository,
            code_revision=self.code_revision,
            transformers_version=self.transformers_version,
        )
        self._activation_validator(self.model)
        if _xformers_effectively_used(self.model):
            raise ValueError("GTE must not use xformers during scoring.")

        started = self._clock()
        raw_scores = self.model.predict(
            ordered_pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            apply_softmax=False,
            convert_to_numpy=True,
        )
        finished = self._clock()
        latency = _finite_duration(
            finished - started,
            label="query_latency_seconds",
        )
        scores = _score_values(raw_scores, len(ordered_pairs))
        self._latencies.append(latency)
        self._scored_pair_count += len(ordered_pairs)

        memory = self._sample_memory()
        self._peak_rss_bytes = max(
            (
                value
                for value in (
                    memory.rss_bytes,
                    memory.peak_rss_bytes,
                    self._peak_rss_bytes,
                )
                if value is not None
            ),
            default=None,
        )
        return scores

    def report(self) -> RerankerReport:
        first_latency = self._latencies[0] if self._latencies else None
        median_latency = (
            float(statistics.median(self._latencies))
            if self._latencies
            else None
        )
        model_snapshot_bytes = self.model_snapshot.size_bytes
        code_snapshot_bytes = self.code_snapshot.size_bytes
        return RerankerReport(
            configuration=GTERerankerConfiguration(
                model_name=self.model_name,
                model_revision=self.revision,
                device=self.actual_device,
                backend=self.actual_backend,
                dtype=self.actual_dtype,
                max_length=self.max_length,
                batch_size=self.batch_size,
                runtime_snapshot_bytes=(
                    model_snapshot_bytes + code_snapshot_bytes
                ),
                cpu_threads=self.cpu_threads,
                dependency_versions=self.dependency_versions,
                download_time_included=False,
                model_repository=self.model_name,
                code_repository=self.code_repository,
                code_revision=self.code_revision,
                model_remote_python_files=self.model_remote_python,
                code_remote_python_files=self.code_remote_python,
                model_allowed_files=GTE_MODEL_FILES,
                code_allowed_files=GTE_CODE_FILES,
                model_files=self.model_snapshot.files,
                code_files=self.code_snapshot.files,
                model_snapshot_bytes=model_snapshot_bytes,
                code_snapshot_bytes=code_snapshot_bytes,
                trust_remote_code=True,
                local_files_only=True,
                offline_mode=True,
                telemetry_disabled=True,
                dynamic_module_cache_isolated=True,
                shared_execution_cache=True,
                offline_preflight_passed=True,
                score_transform=GTE_SCORE_TRANSFORM,
                num_labels=self.num_labels,
                unpad_inputs=self.unpad_inputs,
                use_memory_efficient_attention=(
                    self.use_memory_efficient_attention
                ),
                xformers_present=self.xformers_present,
                xformers_used=self.xformers_used,
                transformers_version=self.transformers_version,
                position_ids_validation_before=(
                    self.position_ids_integrity.validation_before
                ),
                position_ids_repair_required=(
                    self.position_ids_integrity.repair_required
                ),
                position_ids_repair_applied=(
                    self.position_ids_integrity.repair_applied
                ),
                position_ids_validation_after=(
                    self.position_ids_integrity.validation_after
                ),
                position_ids_length=self.position_ids_integrity.length,
                position_ids_dtype=self.position_ids_integrity.dtype,
                position_ids_device=self.position_ids_integrity.device,
                position_ids_module_path=(
                    self.position_ids_integrity.module_path
                ),
                position_ids_repair_strategy=(
                    self.position_ids_integrity.strategy
                ),
            ),
            measurements=RerankerMeasurements(
                model_load_seconds=self.model_load_seconds,
                first_query_latency_seconds=first_latency,
                total_reranker_latency_seconds=sum(self._latencies),
                median_query_latency_seconds=median_latency,
                p95_query_latency_seconds=_nearest_rank_p95(
                    self._latencies
                ),
                scored_query_count=len(self._latencies),
                scored_pair_count=self._scored_pair_count,
                rss_before_load_bytes=self.rss_before_load_bytes,
                rss_after_load_bytes=self.rss_after_load_bytes,
                approximate_peak_rss_bytes=self._peak_rss_bytes,
            ),
        )
