from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from experiments.semantic_reranking.contracts import DependencyVersions
from experiments.semantic_reranking.huggingface import (
    DEFAULT_BATCH_SIZE,
    MINILM_BACKEND,
    MINILM_DEVICE,
    MINILM_DTYPE,
    MINILM_MAX_LENGTH,
    MINILM_MODEL_NAME,
    MINILM_MODEL_REVISION,
    RUNTIME_SNAPSHOT_FILES,
    MiniLMCrossEncoderScorer,
    ProcessMemorySnapshot,
    _load_cross_encoder,
    _resolve_snapshot,
    runtime_snapshot_size_bytes,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VERSIONS = DependencyVersions(
    python="3.12.13",
    sentence_transformers="5.1.0",
    transformers="4.56.0",
    torch="2.8.0",
    huggingface_hub="0.34.0",
    numpy="2.3.0",
    tokenizers="0.22.0",
    safetensors="0.6.0",
)


class SequenceClock:
    def __init__(
        self,
        values: list[float],
        events: list[str] | None = None,
    ) -> None:
        self.values = iter(values)
        self.events = events

    def __call__(self) -> float:
        if self.events is not None:
            self.events.append("clock")
        return next(self.values)


class SequenceMemoryReader:
    def __init__(self, samples: list[ProcessMemorySnapshot]) -> None:
        self.samples = iter(samples)

    def __call__(self) -> ProcessMemorySnapshot:
        return next(self.samples)


class FakeCrossEncoder:
    def __init__(
        self,
        responses: list[object],
        events: list[str] | None = None,
    ) -> None:
        self.model = SimpleNamespace(dtype="torch.float32")
        self.responses = iter(responses)
        self.events = events
        self.calls: list[dict[str, object]] = []

    def get_backend(self) -> str:
        return "torch"

    def predict(self, sentences, **kwargs):
        if self.events is not None:
            self.events.append("predict")
        self.calls.append(
            {
                "sentences": list(sentences),
                **kwargs,
            }
        )
        return next(self.responses)


def _write_runtime_snapshot(path: Path) -> int:
    total = 0
    for index, relative_path in enumerate(
        RUNTIME_SNAPSHOT_FILES,
        start=1,
    ):
        file_path = path / relative_path
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(b"x" * index)
        total += index
    return total


def _build_adapter(
    tmp_path: Path,
    *,
    responses: list[object],
    clock_values: list[float],
    memory_samples: list[ProcessMemorySnapshot] | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    events: list[str] | None = None,
) -> tuple[
    MiniLMCrossEncoderScorer,
    FakeCrossEncoder,
    list[dict[str, object]],
    list[dict[str, object]],
]:
    snapshot_path = tmp_path / "snapshot"
    _write_runtime_snapshot(snapshot_path)
    resolver_calls: list[dict[str, object]] = []
    factory_calls: list[dict[str, object]] = []
    model = FakeCrossEncoder(responses, events)

    def snapshot_resolver(**kwargs: object) -> Path:
        if events is not None:
            events.append("resolve")
        resolver_calls.append(kwargs)
        return snapshot_path

    def cross_encoder_factory(**kwargs: object) -> FakeCrossEncoder:
        if events is not None:
            events.append("factory")
        factory_calls.append(kwargs)
        return model

    samples = memory_samples or [
        ProcessMemorySnapshot(100, 110),
        ProcessMemorySnapshot(200, 220),
        *[
            ProcessMemorySnapshot(210 + index, 230 + index)
            for index in range(len(responses))
        ],
    ]
    adapter = MiniLMCrossEncoderScorer(
        batch_size=batch_size,
        snapshot_resolver=snapshot_resolver,
        cross_encoder_factory=cross_encoder_factory,
        clock=SequenceClock(clock_values, events),
        memory_reader=SequenceMemoryReader(samples),
        version_reader=lambda: VERSIONS,
        thread_reader=lambda: 6,
    )
    return adapter, model, resolver_calls, factory_calls


def test_adapter_pins_snapshot_and_cross_encoder_configuration(
    tmp_path: Path,
) -> None:
    events: list[str] = []

    adapter, _, resolver_calls, factory_calls = _build_adapter(
        tmp_path,
        responses=[],
        clock_values=[10.0, 12.5],
        events=events,
    )
    report = adapter.report()

    assert MINILM_MODEL_REVISION == (
        "1427fd652930e4ba29e8149678df786c240d8825"
    )
    assert len(MINILM_MODEL_REVISION) == 40
    assert resolver_calls == [
        {
            "model_name": MINILM_MODEL_NAME,
            "revision": MINILM_MODEL_REVISION,
            "allow_patterns": RUNTIME_SNAPSHOT_FILES,
        }
    ]
    assert factory_calls == [
        {
            "model_name": MINILM_MODEL_NAME,
            "revision": MINILM_MODEL_REVISION,
            "device": MINILM_DEVICE,
            "backend": MINILM_BACKEND,
            "max_length": MINILM_MAX_LENGTH,
        }
    ]
    assert events[:4] == ["resolve", "clock", "factory", "clock"]
    assert not hasattr(adapter.model, "dtype")
    assert adapter.model.model.dtype == "torch.float32"
    assert report.configuration.model_name == MINILM_MODEL_NAME
    assert report.configuration.model_revision == MINILM_MODEL_REVISION
    assert report.configuration.device == "cpu"
    assert report.configuration.backend == "torch"
    assert report.configuration.dtype == "float32"
    assert report.configuration.max_length == 512
    assert report.configuration.batch_size == 8
    assert report.configuration.runtime_snapshot_bytes == 21
    assert report.configuration.cpu_threads == 6
    assert report.configuration.dependency_versions == VERSIONS
    assert report.configuration.download_time_included is False
    assert report.measurements.model_load_seconds == pytest.approx(2.5)
    assert report.measurements.rss_before_load_bytes == 100
    assert report.measurements.rss_after_load_bytes == 200
    assert report.measurements.approximate_peak_rss_bytes == 220


def test_default_snapshot_resolver_pins_revision_and_allowlist(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    snapshot_download = Mock(return_value=str(tmp_path / "snapshot"))
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=snapshot_download),
    )

    resolved = _resolve_snapshot(
        model_name=MINILM_MODEL_NAME,
        revision=MINILM_MODEL_REVISION,
        allow_patterns=RUNTIME_SNAPSHOT_FILES,
    )

    assert resolved == tmp_path / "snapshot"
    snapshot_download.assert_called_once_with(
        repo_id=MINILM_MODEL_NAME,
        revision=MINILM_MODEL_REVISION,
        allow_patterns=list(RUNTIME_SNAPSHOT_FILES),
    )


def test_default_cross_encoder_loader_is_pinned_and_local_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = FakeCrossEncoder([])
    cross_encoder = Mock(return_value=model)
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(CrossEncoder=cross_encoder),
    )

    loaded = _load_cross_encoder(
        model_name=MINILM_MODEL_NAME,
        revision=MINILM_MODEL_REVISION,
        device=MINILM_DEVICE,
        backend=MINILM_BACKEND,
        max_length=MINILM_MAX_LENGTH,
    )

    assert loaded is model
    cross_encoder.assert_called_once_with(
        MINILM_MODEL_NAME,
        revision=MINILM_MODEL_REVISION,
        device="cpu",
        backend="torch",
        max_length=512,
        local_files_only=True,
        trust_remote_code=False,
    )


def test_adapter_scores_exact_pairs_and_reports_latency_and_memory(
    tmp_path: Path,
) -> None:
    responses = [[0.3, 0.8], [0.5], [0.1, 0.2, 0.4]]
    memory_samples = [
        ProcessMemorySnapshot(100, 110),
        ProcessMemorySnapshot(200, 220),
        ProcessMemorySnapshot(210, 230),
        ProcessMemorySnapshot(240, 250),
        ProcessMemorySnapshot(230, 260),
    ]
    adapter, model, _, _ = _build_adapter(
        tmp_path,
        responses=responses,
        clock_values=[0.0, 2.0, 10.0, 11.0, 20.0, 22.0, 30.0, 34.0],
        memory_samples=memory_samples,
        batch_size=4,
    )
    first_pairs = [("query one", "document A"), ("query one", "document B")]
    second_pairs = [("query two", "document C")]
    third_pairs = [
        ("query three", "document D"),
        ("query three", "document E"),
        ("query three", "document F"),
    ]

    assert adapter.score(first_pairs) == [0.3, 0.8]
    assert adapter.score(second_pairs) == [0.5]
    assert adapter.score(third_pairs) == [0.1, 0.2, 0.4]

    assert [call["sentences"] for call in model.calls] == [
        first_pairs,
        second_pairs,
        third_pairs,
    ]
    for call in model.calls:
        assert call["batch_size"] == 4
        assert call["show_progress_bar"] is False
        assert call["apply_softmax"] is False
        assert call["convert_to_numpy"] is True

    measurements = adapter.report().measurements
    assert measurements.first_query_latency_seconds == 1.0
    assert measurements.total_reranker_latency_seconds == 7.0
    assert measurements.median_query_latency_seconds == 2.0
    assert measurements.p95_query_latency_seconds == 4.0
    assert measurements.scored_query_count == 3
    assert measurements.scored_pair_count == 6
    assert measurements.approximate_peak_rss_bytes == 260


@pytest.mark.parametrize(
    ("response", "message"),
    [
        ([0.1], "score count"),
        ([0.1, float("nan")], "finite scalar"),
        ([0.1, float("inf")], "finite scalar"),
        ([0.1, float("-inf")], "finite scalar"),
        ([0.1, True], "finite scalar"),
        ([[0.1], [0.2]], "finite scalar"),
    ],
)
def test_adapter_rejects_invalid_cross_encoder_scores(
    tmp_path: Path,
    response: object,
    message: str,
) -> None:
    adapter, _, _, _ = _build_adapter(
        tmp_path,
        responses=[response],
        clock_values=[0.0, 1.0, 2.0, 3.0],
    )

    with pytest.raises(ValueError, match=message):
        adapter.score([("query", "document one"), ("query", "document two")])


@pytest.mark.parametrize(
    ("override", "value", "message"),
    [
        ("model_name", "another/model", "model_name"),
        ("revision", "main", "revision"),
        ("device", "cuda", "device"),
        ("backend", "onnx", "backend"),
        ("dtype", "float16", "dtype"),
        ("max_length", 256, "max_length"),
        ("batch_size", 0, "batch_size"),
        ("batch_size", True, "batch_size"),
    ],
)
def test_invalid_configuration_fails_before_snapshot_resolution(
    override: str,
    value: object,
    message: str,
) -> None:
    resolver = Mock(name="snapshot_resolver")
    arguments: dict[str, object] = {
        "snapshot_resolver": resolver,
        override: value,
    }

    with pytest.raises(ValueError, match=message):
        MiniLMCrossEncoderScorer(**arguments)

    resolver.assert_not_called()


@pytest.mark.parametrize(
    ("model", "message"),
    [
        (
            SimpleNamespace(model=SimpleNamespace(dtype="torch.float32")),
            "loaded backend",
        ),
        (
            SimpleNamespace(
                get_backend=lambda: "torch",
                model=SimpleNamespace(),
            ),
            "loaded dtype",
        ),
    ],
)
def test_adapter_rejects_unverifiable_loaded_runtime_configuration(
    tmp_path: Path,
    model: object,
    message: str,
) -> None:
    snapshot_path = tmp_path / "snapshot"
    _write_runtime_snapshot(snapshot_path)

    with pytest.raises(ValueError, match=message):
        MiniLMCrossEncoderScorer(
            snapshot_resolver=lambda **_: snapshot_path,
            cross_encoder_factory=lambda **_: model,
        )


def test_runtime_snapshot_size_counts_only_required_files(
    tmp_path: Path,
) -> None:
    snapshot_path = tmp_path / "snapshot"
    expected_size = _write_runtime_snapshot(snapshot_path)
    optional_file = snapshot_path / "onnx" / "model.onnx"
    optional_file.parent.mkdir()
    optional_file.write_bytes(b"optional" * 100)
    (snapshot_path / "pytorch_model.bin").write_bytes(b"duplicate" * 100)

    assert runtime_snapshot_size_bytes(snapshot_path) == expected_size


def test_runtime_snapshot_size_requires_every_runtime_file(
    tmp_path: Path,
) -> None:
    snapshot_path = tmp_path / "snapshot"
    _write_runtime_snapshot(snapshot_path)
    (snapshot_path / RUNTIME_SNAPSHOT_FILES[-1]).unlink()

    with pytest.raises(FileNotFoundError, match="snapshot file is missing"):
        runtime_snapshot_size_bytes(snapshot_path)


def test_importing_adapter_does_not_load_ml_integrations() -> None:
    script = """
import importlib.abc
import sys

blocked = {
    "chromadb",
    "huggingface_hub",
    "sentence_transformers",
    "torch",
    "transformers",
}

class BlockedImportFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] in blocked:
            raise AssertionError(f"unexpected integration import: {fullname}")
        return None

sys.meta_path.insert(0, BlockedImportFinder())
import experiments.semantic_reranking.huggingface as adapter

assert adapter.MINILM_MODEL_REVISION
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
