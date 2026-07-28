from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Literal, Protocol


RerankingClassification = Literal["improved", "regressed", "unchanged"]
QueryDocumentPair = tuple[str, str]


class CandidateScorer(Protocol):
    """Score ordered query-document pairs without prescribing an ML backend."""

    def score(self, pairs: Sequence[QueryDocumentPair]) -> Sequence[float]: ...


@dataclass(frozen=True)
class DependencyVersions:
    python: str
    sentence_transformers: str | None
    transformers: str | None
    torch: str | None
    huggingface_hub: str | None
    numpy: str | None
    tokenizers: str | None
    safetensors: str | None


@dataclass(frozen=True)
class RerankerConfiguration:
    model_name: str
    model_revision: str
    device: str
    backend: str
    dtype: str
    max_length: int
    batch_size: int
    runtime_snapshot_bytes: int
    cpu_threads: int
    dependency_versions: DependencyVersions
    download_time_included: bool


@dataclass(frozen=True)
class SnapshotFileIntegrity:
    path: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class GTERerankerConfiguration(RerankerConfiguration):
    model_repository: str
    code_repository: str
    code_revision: str
    model_remote_python_files: tuple[str, ...]
    code_remote_python_files: tuple[str, ...]
    model_allowed_files: tuple[str, ...]
    code_allowed_files: tuple[str, ...]
    model_files: tuple[SnapshotFileIntegrity, ...]
    code_files: tuple[SnapshotFileIntegrity, ...]
    model_snapshot_bytes: int
    code_snapshot_bytes: int
    trust_remote_code: bool
    local_files_only: bool
    offline_mode: bool
    telemetry_disabled: bool
    dynamic_module_cache_isolated: bool
    shared_execution_cache: bool
    offline_preflight_passed: bool
    score_transform: str
    num_labels: int
    unpad_inputs: bool
    use_memory_efficient_attention: bool
    xformers_present: bool
    xformers_used: bool
    transformers_version: str
    position_ids_validation_before: bool
    position_ids_repair_required: bool
    position_ids_repair_applied: bool
    position_ids_validation_after: bool
    position_ids_length: int
    position_ids_dtype: str
    position_ids_device: str
    position_ids_module_path: str
    position_ids_repair_strategy: str


@dataclass(frozen=True)
class RerankerMeasurements:
    model_load_seconds: float
    first_query_latency_seconds: float | None
    total_reranker_latency_seconds: float
    median_query_latency_seconds: float | None
    p95_query_latency_seconds: float | None
    scored_query_count: int
    scored_pair_count: int
    rss_before_load_bytes: int | None
    rss_after_load_bytes: int | None
    approximate_peak_rss_bytes: int | None


@dataclass(frozen=True)
class RerankerReport:
    configuration: RerankerConfiguration
    measurements: RerankerMeasurements


class RerankerReportProvider(Protocol):
    def report(self) -> RerankerReport: ...


@dataclass(frozen=True)
class SmokePairResult:
    pair_index: int
    query: str
    document: str
    score: float


@dataclass(frozen=True)
class RerankerSmokeRun:
    schema_version: str
    mode: str
    scorer_name: str
    pair_count: int
    pairs: list[SmokePairResult]
    reranker: RerankerConfiguration
    measurements: RerankerMeasurements

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class MetricSet:
    recall_at_1: float | None
    recall_at_3: float | None
    recall_at_5: float | None
    recall_at_10: float | None
    mrr_at_10: float | None
    answerable_cases: int
    misses_at_10: int


@dataclass(frozen=True)
class MacroMetricSet:
    recall_at_1: float | None
    recall_at_3: float | None
    recall_at_5: float | None
    recall_at_10: float | None
    mrr_at_10: float | None


@dataclass(frozen=True)
class ComparisonCounts:
    improved: int
    regressed: int
    unchanged: int


@dataclass(frozen=True)
class BaselineRankingEntry:
    rank: int
    retrieved_faq_id: str
    retrieved_question: str
    document: str
    distance: float
    similarity: float
    is_expected_target: bool | None


@dataclass(frozen=True)
class RerankedRankingEntry:
    rank: int
    baseline_rank: int
    retrieved_faq_id: str
    retrieved_question: str
    document: str
    distance: float
    similarity: float
    reranker_score: float
    is_expected_target: bool | None


@dataclass(frozen=True)
class CaseComparison:
    case_id: str
    query: str
    intent: str
    confusion_group: str | None
    expected_faq_id: str | None
    baseline_expected_rank: int | None
    reranked_expected_rank: int | None
    baseline_top1_faq_id: str
    reranked_top1_faq_id: str
    baseline_reciprocal_rank: float | None
    reranked_reciprocal_rank: float | None
    reranker_top1_score: float
    reranker_top1_top2_margin: float | None
    rank_change: int | None
    reciprocal_rank_change: float | None
    classification: RerankingClassification
    baseline_ranking: list[BaselineRankingEntry]
    reranked_ranking: list[RerankedRankingEntry]


@dataclass(frozen=True)
class RankingComparisonMetrics:
    baseline: MetricSet
    reranked: MetricSet
    comparison: ComparisonCounts


@dataclass(frozen=True)
class ConfusionGroupMetrics:
    confusion_group: str
    case_count: int
    baseline: MetricSet
    reranked: MetricSet
    comparison: ComparisonCounts


@dataclass(frozen=True)
class TargetMetrics:
    expected_faq_id: str
    case_count: int
    baseline: MetricSet
    reranked: MetricSet


@dataclass(frozen=True)
class MacroMetrics:
    target_count: int
    baseline: MacroMetricSet
    reranked: MacroMetricSet
    by_expected_faq_id: list[TargetMetrics]


@dataclass(frozen=True)
class RerankingMetadata:
    schema_version: str
    baseline_commit: str
    selected_split: str
    embedding_model: str
    scorer_name: str
    requested_top_k: int
    effective_top_k: int
    corpus_sha256: str
    expected_corpus_sha256: str
    document_count: int
    dataset_schema_version: str
    case_count: int
    reranker: RerankerConfiguration | None
    measurements: RerankerMeasurements | None


@dataclass(frozen=True)
class SemanticRerankingRun:
    metadata: RerankingMetadata
    metrics: RankingComparisonMetrics
    confusion_groups: list[ConfusionGroupMetrics]
    macro_metrics: MacroMetrics
    cases: list[CaseComparison]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
