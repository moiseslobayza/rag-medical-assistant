from __future__ import annotations

import ctypes
import importlib.metadata
import math
import os
import platform
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Protocol

from .contracts import (
    DependencyVersions,
    QueryDocumentPair,
    RerankerConfiguration,
    RerankerMeasurements,
    RerankerReport,
)


MINILM_MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
MINILM_MODEL_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"
MINILM_DEVICE = "cpu"
MINILM_BACKEND = "torch"
MINILM_DTYPE = "float32"
MINILM_MAX_LENGTH = 512
DEFAULT_BATCH_SIZE = 8
RUNTIME_SNAPSHOT_FILES = (
    "config.json",
    "model.safetensors",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


class CrossEncoderModel(Protocol):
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
class ProcessMemorySnapshot:
    rss_bytes: int | None
    peak_rss_bytes: int | None


SnapshotResolver = Callable[..., Path]
SnapshotSizeReader = Callable[[Path], int]
CrossEncoderFactory = Callable[..., CrossEncoderModel]
Clock = Callable[[], float]
MemoryReader = Callable[[], ProcessMemorySnapshot]
VersionReader = Callable[[], DependencyVersions]
ThreadReader = Callable[[], int]


def _resolve_snapshot(
    *,
    model_name: str,
    revision: str,
    allow_patterns: Sequence[str],
) -> Path:
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=model_name,
            revision=revision,
            allow_patterns=list(allow_patterns),
        )
    )


def runtime_snapshot_size_bytes(snapshot_path: Path) -> int:
    """Sum only the pinned PyTorch runtime files, following cache symlinks."""

    total = 0
    seen_files: set[Path] = set()
    for relative_path in RUNTIME_SNAPSHOT_FILES:
        file_path = snapshot_path / relative_path
        if not file_path.is_file():
            raise FileNotFoundError(
                f"Required reranker snapshot file is missing: {file_path}"
            )
        resolved = file_path.resolve()
        if resolved not in seen_files:
            total += file_path.stat().st_size
            seen_files.add(resolved)
    return total


def _load_cross_encoder(
    *,
    model_name: str,
    revision: str,
    device: str,
    backend: str,
    max_length: int,
) -> CrossEncoderModel:
    from sentence_transformers import CrossEncoder

    return CrossEncoder(
        model_name,
        revision=revision,
        device=device,
        backend=backend,
        max_length=max_length,
        local_files_only=True,
        trust_remote_code=False,
    )


def _distribution_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _read_dependency_versions() -> DependencyVersions:
    return DependencyVersions(
        python=platform.python_version(),
        sentence_transformers=_distribution_version("sentence-transformers"),
        transformers=_distribution_version("transformers"),
        torch=_distribution_version("torch"),
        huggingface_hub=_distribution_version("huggingface-hub"),
        numpy=_distribution_version("numpy"),
        tokenizers=_distribution_version("tokenizers"),
        safetensors=_distribution_version("safetensors"),
    )


def _read_cpu_threads() -> int:
    try:
        import torch

        threads = int(torch.get_num_threads())
    except (ImportError, AttributeError, TypeError, ValueError):
        threads = int(os.cpu_count() or 1)
    return max(threads, 1)


def _windows_process_memory() -> ProcessMemorySnapshot:
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = (
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemoryCounters),
        wintypes.DWORD,
    )
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    process = kernel32.GetCurrentProcess()
    success = psapi.GetProcessMemoryInfo(
        process,
        ctypes.byref(counters),
        counters.cb,
    )
    if not success:
        return ProcessMemorySnapshot(None, None)
    return ProcessMemorySnapshot(
        rss_bytes=int(counters.WorkingSetSize),
        peak_rss_bytes=int(counters.PeakWorkingSetSize),
    )


def _posix_process_memory() -> ProcessMemorySnapshot:
    rss_bytes: int | None = None
    peak_rss_bytes: int | None = None
    try:
        statm = Path("/proc/self/statm")
        if statm.is_file():
            resident_pages = int(
                statm.read_text(encoding="ascii").split()[1]
            )
            rss_bytes = resident_pages * int(os.sysconf("SC_PAGE_SIZE"))
    except (OSError, ValueError, IndexError):
        rss_bytes = None

    try:
        import resource

        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        peak_rss_bytes = peak if sys.platform == "darwin" else peak * 1024
    except (ImportError, OSError, ValueError):
        peak_rss_bytes = None
    return ProcessMemorySnapshot(rss_bytes, peak_rss_bytes)


def _read_process_memory() -> ProcessMemorySnapshot:
    try:
        if os.name == "nt":
            return _windows_process_memory()
        return _posix_process_memory()
    except (AttributeError, OSError, TypeError, ValueError):
        return ProcessMemorySnapshot(None, None)


def _normalized_dtype(value: object) -> str:
    return str(value).removeprefix("torch.").casefold()


def _loaded_backend(model: object) -> str:
    get_backend = getattr(model, "get_backend", None)
    if not callable(get_backend):
        raise ValueError("CrossEncoder did not expose its loaded backend.")
    return str(get_backend())


def _loaded_dtype(model: object) -> str:
    value = getattr(model, "dtype", None)
    if value is None:
        inner_model = getattr(model, "model", None)
        value = getattr(inner_model, "dtype", None)
    if value is None:
        raise ValueError("CrossEncoder did not expose its loaded dtype.")
    return _normalized_dtype(value)


def _validate_positive_integer(value: int, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be an integer greater than or equal to 1.")
    return value


def _validate_configuration(
    *,
    model_name: str,
    revision: str,
    device: str,
    backend: str,
    dtype: str,
    max_length: int,
    batch_size: int,
) -> None:
    fixed_values = {
        "model_name": (model_name, MINILM_MODEL_NAME),
        "revision": (revision, MINILM_MODEL_REVISION),
        "device": (device, MINILM_DEVICE),
        "backend": (backend, MINILM_BACKEND),
        "dtype": (dtype, MINILM_DTYPE),
    }
    for label, (actual, expected) in fixed_values.items():
        if actual != expected:
            raise ValueError(
                f"{label} must be the pinned MiniLM value: {expected}"
            )
    if max_length != MINILM_MAX_LENGTH:
        raise ValueError(
            f"max_length must be the pinned MiniLM value: {MINILM_MAX_LENGTH}"
        )
    _validate_positive_integer(batch_size, label="batch_size")


def _finite_duration(value: float, *, label: str) -> float:
    duration = float(value)
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"{label} must be a finite non-negative duration.")
    return duration


def _memory_value(value: int | None, *, label: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer or None.")
    return value


def _nearest_rank_p95(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = math.ceil(0.95 * len(ordered)) - 1
    return ordered[max(index, 0)]


def _score_values(raw_scores: object, expected_count: int) -> list[float]:
    if hasattr(raw_scores, "tolist"):
        raw_scores = raw_scores.tolist()
    if isinstance(raw_scores, (str, bytes)) or not isinstance(
        raw_scores,
        Sequence,
    ):
        raise ValueError("CrossEncoder must return one score per input pair.")

    values = list(raw_scores)
    if len(values) != expected_count:
        raise ValueError(
            "CrossEncoder score count does not match input pairs: "
            f"expected {expected_count}, got {len(values)}."
        )

    scores: list[float] = []
    for index, value in enumerate(values, start=1):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(
                f"CrossEncoder score {index} must be a finite scalar."
            )
        score = float(value)
        if not math.isfinite(score):
            raise ValueError(
                f"CrossEncoder score {index} must be a finite scalar."
            )
        scores.append(score)
    return scores


class MiniLMCrossEncoderScorer:
    """Pinned CPU CrossEncoder adapter with injectable offline measurements."""

    def __init__(
        self,
        *,
        model_name: str = MINILM_MODEL_NAME,
        revision: str = MINILM_MODEL_REVISION,
        device: str = MINILM_DEVICE,
        backend: str = MINILM_BACKEND,
        dtype: str = MINILM_DTYPE,
        max_length: int = MINILM_MAX_LENGTH,
        batch_size: int = DEFAULT_BATCH_SIZE,
        snapshot_resolver: SnapshotResolver | None = None,
        snapshot_size_reader: SnapshotSizeReader | None = None,
        cross_encoder_factory: CrossEncoderFactory | None = None,
        clock: Clock = time.perf_counter,
        memory_reader: MemoryReader | None = None,
        version_reader: VersionReader | None = None,
        thread_reader: ThreadReader | None = None,
    ) -> None:
        _validate_configuration(
            model_name=model_name,
            revision=revision,
            device=device,
            backend=backend,
            dtype=dtype,
            max_length=max_length,
            batch_size=batch_size,
        )
        self.model_name = model_name
        self.revision = revision
        self.device = device
        self.backend = backend
        self.expected_dtype = dtype
        self.max_length = max_length
        self.batch_size = batch_size
        self._clock = clock
        self._memory_reader = memory_reader or _read_process_memory

        resolve_snapshot = snapshot_resolver or _resolve_snapshot
        snapshot_path = Path(
            resolve_snapshot(
                model_name=model_name,
                revision=revision,
                allow_patterns=RUNTIME_SNAPSHOT_FILES,
            )
        )
        read_snapshot_size = (
            snapshot_size_reader or runtime_snapshot_size_bytes
        )
        snapshot_size = read_snapshot_size(snapshot_path)
        if (
            isinstance(snapshot_size, bool)
            or not isinstance(snapshot_size, int)
            or snapshot_size < 0
        ):
            raise ValueError(
                "runtime_snapshot_bytes must be a non-negative integer."
            )
        self.runtime_snapshot_bytes = snapshot_size

        before_load = self._sample_memory()
        load_started = self._clock()
        create_cross_encoder = (
            cross_encoder_factory or _load_cross_encoder
        )
        self.model = create_cross_encoder(
            model_name=model_name,
            revision=revision,
            device=device,
            backend=backend,
            max_length=max_length,
        )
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
                f"CrossEncoder loaded backend {actual_backend}, expected {backend}."
            )
        actual_dtype = _loaded_dtype(self.model)
        if actual_dtype != dtype:
            raise ValueError(
                f"CrossEncoder loaded dtype {actual_dtype}, expected {dtype}."
            )
        self.actual_backend = actual_backend
        self.actual_dtype = actual_dtype

        read_versions = version_reader or _read_dependency_versions
        self.dependency_versions = read_versions()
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
        observed_peak = max(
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
        self._peak_rss_bytes = observed_peak
        return scores

    def report(self) -> RerankerReport:
        first_latency = self._latencies[0] if self._latencies else None
        median_latency = (
            float(statistics.median(self._latencies))
            if self._latencies
            else None
        )
        return RerankerReport(
            configuration=RerankerConfiguration(
                model_name=self.model_name,
                model_revision=self.revision,
                device=self.device,
                backend=self.actual_backend,
                dtype=self.actual_dtype,
                max_length=self.max_length,
                batch_size=self.batch_size,
                runtime_snapshot_bytes=self.runtime_snapshot_bytes,
                cpu_threads=self.cpu_threads,
                dependency_versions=self.dependency_versions,
                download_time_included=False,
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
