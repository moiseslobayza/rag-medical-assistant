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


@dataclass(frozen=True)
class SemanticRerankingRun:
    metadata: RerankingMetadata
    metrics: RankingComparisonMetrics
    confusion_groups: list[ConfusionGroupMetrics]
    macro_metrics: MacroMetrics
    cases: list[CaseComparison]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
