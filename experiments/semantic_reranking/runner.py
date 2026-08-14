from __future__ import annotations

import csv
import json
import math
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Protocol

from src.evaluation_dataset import (
    ANSWERABLE_VALUES,
    REQUIRED_EVALUATION_COLUMNS,
    SEMANTIC_RETRIEVAL_DATASET_SCHEMA_VERSION,
    VALID_SPLITS,
    SemanticEvaluationCase,
)
from src.knowledge_base import (
    build_documents,
    build_ids,
    build_metadatas,
    load_knowledge_base,
    validate_knowledge_base,
)
from src.retrieval import ChromaRetriever, RetrievalResult
from src.semantic_benchmark import compute_corpus_sha256

from .contracts import (
    BaselineRankingEntry,
    CandidateScorer,
    CaseComparison,
    ComparisonCounts,
    ConfusionGroupMetrics,
    MacroMetricSet,
    MacroMetrics,
    MetricSet,
    RankingComparisonMetrics,
    RerankedRankingEntry,
    RerankingClassification,
    RerankingMetadata,
    RerankerReport,
    SemanticRerankingRun,
    TargetMetrics,
)


RERANKING_SCHEMA_VERSION = "1.1"
BASELINE_COMMIT = "dfeed35eab04b1ee4b7155dfae8efe4a1dac4f5a"
EXPECTED_CORPUS_SHA256 = (
    "b3009176f1fea729704e38722d47cdb6d861adcec0e07f80180f151c4adbc17c"
)
CANDIDATE_TOP_K = 10
COLLECTION_NAME = "semantic_reranking_experiment"
METRIC_CUTOFFS = (1, 3, 5, 10)
EXPECTED_BASELINE_METRICS = MetricSet(
    recall_at_1=6 / 11,
    recall_at_3=9 / 11,
    recall_at_5=1.0,
    recall_at_10=1.0,
    mrr_at_10=467 / 660,
    answerable_cases=11,
    misses_at_10=0,
)


class Retriever(Protocol):
    def retrieve(self, question: str) -> RetrievalResult: ...


RetrieverFactory = Callable[..., Retriever]
CaseLoader = Callable[..., list[SemanticEvaluationCase]]
ScorerReportProvider = Callable[[], RerankerReport]


@dataclass(frozen=True)
class _Candidate:
    baseline_rank: int
    retrieved_faq_id: str
    retrieved_question: str
    document: str
    distance: float
    similarity: float
    is_expected_target: bool | None


def _required_case_value(
    row: dict[str, str | None],
    field: str,
    row_number: int,
) -> str:
    value = row.get(field)
    if value is None or not value.strip():
        raise ValueError(
            f"Missing required value '{field}' in development row {row_number}."
        )
    return value.strip()


def _normalized_query_key(query: str) -> str:
    compact = " ".join(query.split())
    return unicodedata.normalize("NFKC", compact).casefold()


def _available_faq_ids(
    knowledge_base_path: str | Path,
) -> frozenset[str]:
    knowledge_base = validate_knowledge_base(
        load_knowledge_base(knowledge_base_path)
    )
    faq_ids = knowledge_base["faq_id"].astype(str).tolist()
    duplicates = sorted(
        faq_id
        for faq_id, count in Counter(faq_ids).items()
        if count > 1
    )
    if duplicates:
        raise ValueError(
            "Knowledge base contains duplicate FAQ IDs: "
            f"{', '.join(duplicates)}"
        )
    return frozenset(faq_ids)


def load_development_cases(
    path: str | Path,
    *,
    knowledge_base_path: str | Path,
) -> list[SemanticEvaluationCase]:
    """Load only development labels from the combined versioned CSV."""

    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {dataset_path}")

    available_faq_ids = _available_faq_ids(knowledge_base_path)
    cases: list[SemanticEvaluationCase] = []
    case_ids: set[str] = set()
    query_keys: set[str] = set()
    with dataset_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        fieldnames = reader.fieldnames or []
        duplicate_columns = sorted(
            name
            for name, count in Counter(fieldnames).items()
            if count > 1
        )
        if duplicate_columns:
            raise ValueError(
                "Duplicate evaluation columns: "
                f"{', '.join(duplicate_columns)}"
            )
        missing_columns = REQUIRED_EVALUATION_COLUMNS - set(fieldnames)
        if missing_columns:
            raise ValueError(
                "Missing evaluation columns: "
                f"{', '.join(sorted(missing_columns))}"
            )
        unexpected_columns = set(fieldnames) - REQUIRED_EVALUATION_COLUMNS
        if unexpected_columns:
            raise ValueError(
                "Unexpected evaluation columns: "
                f"{', '.join(sorted(unexpected_columns))}"
            )

        for row_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(
                    f"Malformed evaluation row {row_number}: too many values."
                )
            raw_split = row.get("split")
            split = raw_split.strip().casefold() if raw_split else ""
            if split not in VALID_SPLITS:
                raise ValueError(
                    f"Invalid split in evaluation row {row_number}: {split}."
                )
            if split != "dev":
                continue

            case_id = _required_case_value(row, "case_id", row_number)
            case_id_key = case_id.casefold()
            if case_id_key in case_ids:
                raise ValueError(f"Duplicate development case_id: {case_id}")
            case_ids.add(case_id_key)

            query = _required_case_value(row, "query", row_number)
            query_key = _normalized_query_key(query)
            if query_key in query_keys:
                raise ValueError(
                    f"Duplicate development query in row {row_number}."
                )
            query_keys.add(query_key)

            intent = _required_case_value(row, "intent", row_number)
            answerable_value = _required_case_value(
                row,
                "answerable",
                row_number,
            ).casefold()
            if answerable_value not in ANSWERABLE_VALUES:
                raise ValueError(
                    "Invalid answerable value in development row "
                    f"{row_number}: {answerable_value}."
                )
            answerable = ANSWERABLE_VALUES[answerable_value]

            raw_expected_faq_id = (
                row.get("expected_faq_id") or ""
            ).strip()
            if answerable:
                if not raw_expected_faq_id:
                    raise ValueError(
                        "Answerable development cases require expected_faq_id "
                        f"in row {row_number}."
                    )
                if raw_expected_faq_id not in available_faq_ids:
                    raise ValueError(
                        "Unknown expected_faq_id in development row "
                        f"{row_number}: {raw_expected_faq_id}"
                    )
                expected_faq_id: str | None = raw_expected_faq_id
            else:
                if raw_expected_faq_id:
                    raise ValueError(
                        "Unanswerable development cases cannot define "
                        f"expected_faq_id in row {row_number}."
                    )
                expected_faq_id = None

            confusion_group = (
                row.get("confusion_group") or ""
            ).strip() or None
            cases.append(
                SemanticEvaluationCase(
                    case_id=case_id,
                    query=query,
                    expected_faq_id=expected_faq_id,
                    intent=intent,
                    confusion_group=confusion_group,
                    answerable=answerable,
                    split="dev",
                )
            )

    if not cases:
        raise ValueError("No development cases found for semantic reranking.")
    return cases


def _validate_configuration(
    *,
    split: str,
    embedding_model: str,
    scorer_name: str,
    candidate_top_k: int,
) -> tuple[str, str]:
    if split != "dev":
        raise ValueError("The semantic reranking experiment only accepts split='dev'.")
    model = embedding_model.strip()
    if not model:
        raise ValueError("embedding_model cannot be empty.")
    name = scorer_name.strip()
    if not name:
        raise ValueError("scorer_name cannot be empty.")
    if (
        isinstance(candidate_top_k, bool)
        or not isinstance(candidate_top_k, int)
        or candidate_top_k != CANDIDATE_TOP_K
    ):
        raise ValueError("candidate_top_k must be exactly 10.")
    return model, name


def _finite_number(value: object, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite number.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number.")
    return number


def _build_candidates(
    *,
    case: SemanticEvaluationCase,
    retrieval: RetrievalResult,
    expected_count: int,
) -> list[_Candidate]:
    result_lengths = {
        len(retrieval.documents),
        len(retrieval.metadatas),
        len(retrieval.distances),
    }
    if len(result_lengths) != 1:
        raise ValueError(
            f"Retriever returned misaligned results for case: {case.case_id}"
        )
    result_count = result_lengths.pop()
    if result_count != expected_count:
        raise ValueError(
            "Retriever returned an incomplete candidate set for case "
            f"{case.case_id}: expected {expected_count}, got {result_count}."
        )

    candidates: list[_Candidate] = []
    seen_faq_ids: set[str] = set()
    for rank, (document, metadata, raw_distance) in enumerate(
        zip(
            retrieval.documents,
            retrieval.metadatas,
            retrieval.distances,
        ),
        start=1,
    ):
        if not isinstance(document, str) or not document.strip():
            raise ValueError(
                f"Retriever returned an empty document for case: {case.case_id}"
            )
        if not isinstance(metadata, Mapping):
            raise ValueError(
                f"Retriever returned invalid metadata for case: {case.case_id}"
            )
        question = str(metadata.get("pregunta_original", "")).strip()
        if not question:
            raise ValueError(
                "Retriever metadata must include pregunta_original for case: "
                f"{case.case_id}"
            )
        faq_id = str(metadata.get("faq_id", "")).strip()
        if not faq_id:
            raise ValueError(
                "Retriever metadata must include faq_id for case: "
                f"{case.case_id}"
            )
        if faq_id in seen_faq_ids:
            raise ValueError(
                "Retriever returned a duplicate FAQ candidate for case "
                f"{case.case_id}: {faq_id}"
            )
        seen_faq_ids.add(faq_id)

        distance = _finite_number(
            raw_distance,
            label=f"Retriever distance for case {case.case_id}",
        )
        candidates.append(
            _Candidate(
                baseline_rank=rank,
                retrieved_faq_id=faq_id,
                retrieved_question=question,
                document=document,
                distance=distance,
                similarity=1.0 - distance,
                is_expected_target=(
                    None
                    if case.expected_faq_id is None
                    else faq_id == case.expected_faq_id
                ),
            )
        )
    return candidates


def _score_candidates(
    *,
    case: SemanticEvaluationCase,
    candidates: Sequence[_Candidate],
    scorer: CandidateScorer,
) -> list[float]:
    pairs = [(case.query, candidate.document) for candidate in candidates]
    raw_scores = scorer.score(pairs)
    if isinstance(raw_scores, (str, bytes)):
        raise ValueError(
            f"Scorer returned invalid scores for case: {case.case_id}"
        )
    try:
        values = list(raw_scores)
    except TypeError as error:
        raise ValueError(
            f"Scorer returned invalid scores for case: {case.case_id}"
        ) from error
    if len(values) != len(candidates):
        raise ValueError(
            "Scorer returned a score count that does not match candidates for "
            f"case {case.case_id}: expected {len(candidates)}, got {len(values)}."
        )
    return [
        _finite_number(
            value,
            label=f"Reranker score {index} for case {case.case_id}",
        )
        for index, value in enumerate(values, start=1)
    ]


def _baseline_ranking(
    candidates: Sequence[_Candidate],
) -> list[BaselineRankingEntry]:
    return [
        BaselineRankingEntry(
            rank=candidate.baseline_rank,
            retrieved_faq_id=candidate.retrieved_faq_id,
            retrieved_question=candidate.retrieved_question,
            document=candidate.document,
            distance=candidate.distance,
            similarity=candidate.similarity,
            is_expected_target=candidate.is_expected_target,
        )
        for candidate in candidates
    ]


def _reranked_ranking(
    candidates: Sequence[_Candidate],
    scores: Sequence[float],
) -> list[RerankedRankingEntry]:
    ordered = sorted(
        zip(candidates, scores),
        key=lambda item: (-item[1], item[0].baseline_rank),
    )
    reranked = [
        RerankedRankingEntry(
            rank=rank,
            baseline_rank=candidate.baseline_rank,
            retrieved_faq_id=candidate.retrieved_faq_id,
            retrieved_question=candidate.retrieved_question,
            document=candidate.document,
            distance=candidate.distance,
            similarity=candidate.similarity,
            reranker_score=score,
            is_expected_target=candidate.is_expected_target,
        )
        for rank, (candidate, score) in enumerate(ordered, start=1)
    ]
    _validate_candidate_preservation(candidates, reranked)
    return reranked


def _validate_candidate_preservation(
    baseline: Sequence[_Candidate],
    reranked: Sequence[RerankedRankingEntry],
) -> None:
    baseline_candidates = {
        (
            candidate.baseline_rank,
            candidate.retrieved_faq_id,
            candidate.retrieved_question,
            candidate.document,
            candidate.distance,
        )
        for candidate in baseline
    }
    reranked_candidates = {
        (
            candidate.baseline_rank,
            candidate.retrieved_faq_id,
            candidate.retrieved_question,
            candidate.document,
            candidate.distance,
        )
        for candidate in reranked
    }
    if (
        len(baseline_candidates) != len(baseline)
        or len(reranked_candidates) != len(reranked)
        or baseline_candidates != reranked_candidates
    ):
        raise ValueError(
            "Reranking must preserve every candidate exactly once."
        )


def _expected_rank(
    ranking: Sequence[BaselineRankingEntry | RerankedRankingEntry],
) -> int | None:
    return next(
        (entry.rank for entry in ranking if entry.is_expected_target is True),
        None,
    )


def _reciprocal_rank(
    expected_faq_id: str | None,
    rank: int | None,
) -> float | None:
    if expected_faq_id is None:
        return None
    if rank is None or rank > CANDIDATE_TOP_K:
        return 0.0
    return 1.0 / rank


def _classification(
    baseline_rank: int | None,
    reranked_rank: int | None,
) -> RerankingClassification:
    if baseline_rank is None or reranked_rank is None:
        return "unchanged"
    if reranked_rank < baseline_rank:
        return "improved"
    if reranked_rank > baseline_rank:
        return "regressed"
    return "unchanged"


def _build_case_comparison(
    *,
    case: SemanticEvaluationCase,
    baseline: list[BaselineRankingEntry],
    reranked: list[RerankedRankingEntry],
) -> CaseComparison:
    baseline_rank = _expected_rank(baseline)
    reranked_rank = _expected_rank(reranked)
    baseline_rr = _reciprocal_rank(case.expected_faq_id, baseline_rank)
    reranked_rr = _reciprocal_rank(case.expected_faq_id, reranked_rank)
    answerable_with_ranks = (
        case.expected_faq_id is not None
        and baseline_rank is not None
        and reranked_rank is not None
    )
    rank_change = (
        baseline_rank - reranked_rank
        if answerable_with_ranks
        else None
    )
    reciprocal_rank_change = (
        float(reranked_rr) - float(baseline_rr)
        if baseline_rr is not None and reranked_rr is not None
        else None
    )
    margin = (
        reranked[0].reranker_score - reranked[1].reranker_score
        if len(reranked) >= 2
        else None
    )

    return CaseComparison(
        case_id=case.case_id,
        query=case.query,
        intent=case.intent,
        confusion_group=case.confusion_group,
        expected_faq_id=case.expected_faq_id,
        baseline_expected_rank=baseline_rank,
        reranked_expected_rank=reranked_rank,
        baseline_top1_faq_id=baseline[0].retrieved_faq_id,
        reranked_top1_faq_id=reranked[0].retrieved_faq_id,
        baseline_reciprocal_rank=baseline_rr,
        reranked_reciprocal_rank=reranked_rr,
        reranker_top1_score=reranked[0].reranker_score,
        reranker_top1_top2_margin=margin,
        rank_change=rank_change,
        reciprocal_rank_change=reciprocal_rank_change,
        classification=_classification(baseline_rank, reranked_rank),
        baseline_ranking=baseline,
        reranked_ranking=reranked,
    )


def _metrics(
    cases: Sequence[CaseComparison],
    *,
    ranking: str,
) -> MetricSet:
    answerable = [
        case for case in cases if case.expected_faq_id is not None
    ]
    total = len(answerable)
    rank_field = (
        "baseline_expected_rank"
        if ranking == "baseline"
        else "reranked_expected_rank"
    )
    rr_field = (
        "baseline_reciprocal_rank"
        if ranking == "baseline"
        else "reranked_reciprocal_rank"
    )

    def recall(cutoff: int) -> float | None:
        if not total:
            return None
        hits = sum(
            rank is not None and rank <= cutoff
            for rank in (getattr(case, rank_field) for case in answerable)
        )
        return hits / total

    mrr = (
        sum(float(getattr(case, rr_field) or 0.0) for case in answerable)
        / total
        if total
        else None
    )
    return MetricSet(
        recall_at_1=recall(1),
        recall_at_3=recall(3),
        recall_at_5=recall(5),
        recall_at_10=recall(10),
        mrr_at_10=mrr,
        answerable_cases=total,
        misses_at_10=sum(
            getattr(case, rank_field) is None
            or int(getattr(case, rank_field)) > 10
            for case in answerable
        ),
    )


def _comparison_counts(
    cases: Sequence[CaseComparison],
) -> ComparisonCounts:
    answerable = [
        case for case in cases if case.expected_faq_id is not None
    ]
    return ComparisonCounts(
        improved=sum(case.classification == "improved" for case in answerable),
        regressed=sum(case.classification == "regressed" for case in answerable),
        unchanged=sum(case.classification == "unchanged" for case in answerable),
    )


def _comparison_metrics(
    cases: Sequence[CaseComparison],
) -> RankingComparisonMetrics:
    return RankingComparisonMetrics(
        baseline=_metrics(cases, ranking="baseline"),
        reranked=_metrics(cases, ranking="reranked"),
        comparison=_comparison_counts(cases),
    )


def _confusion_group_metrics(
    cases: Sequence[CaseComparison],
) -> list[ConfusionGroupMetrics]:
    grouped: dict[str, list[CaseComparison]] = {}
    for case in cases:
        if case.confusion_group is not None:
            grouped.setdefault(case.confusion_group, []).append(case)

    return [
        ConfusionGroupMetrics(
            confusion_group=group_name,
            case_count=len(group_cases),
            baseline=_metrics(group_cases, ranking="baseline"),
            reranked=_metrics(group_cases, ranking="reranked"),
            comparison=_comparison_counts(group_cases),
        )
        for group_name, group_cases in grouped.items()
    ]


def _macro_average(
    metrics: Sequence[MetricSet],
) -> MacroMetricSet:
    if not metrics:
        return MacroMetricSet(
            recall_at_1=None,
            recall_at_3=None,
            recall_at_5=None,
            recall_at_10=None,
            mrr_at_10=None,
        )

    def mean(field: str) -> float:
        values = [float(getattr(row, field)) for row in metrics]
        return sum(values) / len(values)

    return MacroMetricSet(
        recall_at_1=mean("recall_at_1"),
        recall_at_3=mean("recall_at_3"),
        recall_at_5=mean("recall_at_5"),
        recall_at_10=mean("recall_at_10"),
        mrr_at_10=mean("mrr_at_10"),
    )


def _macro_metrics(cases: Sequence[CaseComparison]) -> MacroMetrics:
    grouped: dict[str, list[CaseComparison]] = {}
    for case in cases:
        if case.expected_faq_id is not None:
            grouped.setdefault(case.expected_faq_id, []).append(case)

    targets = [
        TargetMetrics(
            expected_faq_id=faq_id,
            case_count=len(target_cases),
            baseline=_metrics(target_cases, ranking="baseline"),
            reranked=_metrics(target_cases, ranking="reranked"),
        )
        for faq_id, target_cases in grouped.items()
    ]
    return MacroMetrics(
        target_count=len(targets),
        baseline=_macro_average([target.baseline for target in targets]),
        reranked=_macro_average([target.reranked for target in targets]),
        by_expected_faq_id=targets,
    )


def _assert_expected_baseline(
    actual: MetricSet,
    expected: MetricSet,
) -> None:
    if (
        actual.answerable_cases != expected.answerable_cases
        or actual.misses_at_10 != expected.misses_at_10
    ):
        raise ValueError(
            "Baseline counts do not match the versioned reference."
        )
    for field in (
        "recall_at_1",
        "recall_at_3",
        "recall_at_5",
        "recall_at_10",
        "mrr_at_10",
    ):
        actual_value = getattr(actual, field)
        expected_value = getattr(expected, field)
        if (
            actual_value is None
            or expected_value is None
            or not math.isclose(
                actual_value,
                expected_value,
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        ):
            raise ValueError(
                "Baseline metric does not match the versioned reference: "
                f"{field}."
            )


def _validate_reranker_report(
    report: RerankerReport,
    *,
    expected_queries: int,
    expected_pairs: int,
) -> None:
    configuration = report.configuration
    measurements = report.measurements
    if (
        isinstance(configuration.max_length, bool)
        or configuration.max_length < 1
        or isinstance(configuration.batch_size, bool)
        or configuration.batch_size < 1
        or isinstance(configuration.cpu_threads, bool)
        or configuration.cpu_threads < 1
        or isinstance(configuration.runtime_snapshot_bytes, bool)
        or configuration.runtime_snapshot_bytes < 0
    ):
        raise ValueError("Reranker configuration contains invalid numeric values.")
    if configuration.download_time_included:
        raise ValueError(
            "Reranker download time must be excluded from measurements."
        )
    if measurements.scored_query_count != expected_queries:
        raise ValueError(
            "Reranker report query count does not match evaluated cases."
        )
    if measurements.scored_pair_count != expected_pairs:
        raise ValueError(
            "Reranker report pair count does not match evaluated candidates."
        )
    for field in (
        "model_load_seconds",
        "total_reranker_latency_seconds",
    ):
        value = getattr(measurements, field)
        if not math.isfinite(value) or value < 0:
            raise ValueError(
                f"Reranker measurement {field} must be finite and non-negative."
            )
    for field in (
        "first_query_latency_seconds",
        "median_query_latency_seconds",
        "p95_query_latency_seconds",
    ):
        value = getattr(measurements, field)
        if value is None or not math.isfinite(value) or value < 0:
            raise ValueError(
                f"Reranker measurement {field} must be finite and non-negative."
            )
    for field in (
        "rss_before_load_bytes",
        "rss_after_load_bytes",
        "approximate_peak_rss_bytes",
    ):
        value = getattr(measurements, field)
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
        ):
            raise ValueError(
                f"Reranker measurement {field} must be non-negative or null."
            )


def run_semantic_reranking_experiment(
    *,
    dataset_path: str | Path,
    knowledge_base_path: str | Path,
    embedding_model: str,
    scorer_name: str,
    scorer: CandidateScorer,
    split: str = "dev",
    candidate_top_k: int = CANDIDATE_TOP_K,
    expected_corpus_sha256: str = EXPECTED_CORPUS_SHA256,
    expected_baseline_metrics: MetricSet | None = EXPECTED_BASELINE_METRICS,
    retriever_factory: RetrieverFactory | None = None,
    case_loader: CaseLoader = load_development_cases,
    scorer_report_provider: ScorerReportProvider | None = None,
) -> SemanticRerankingRun:
    """Compare Chroma order with an injected scorer over the same dev candidates."""

    model, normalized_scorer_name = _validate_configuration(
        split=split,
        embedding_model=embedding_model,
        scorer_name=scorer_name,
        candidate_top_k=candidate_top_k,
    )

    knowledge_base = validate_knowledge_base(
        load_knowledge_base(knowledge_base_path)
    )
    faq_ids = knowledge_base["faq_id"].astype(str).tolist()
    questions = knowledge_base["question"].astype(str).tolist()
    answers = knowledge_base["answer"].astype(str).tolist()
    corpus_sha256 = compute_corpus_sha256(faq_ids, questions, answers)
    if corpus_sha256 != expected_corpus_sha256:
        raise ValueError(
            "Corpus SHA-256 does not match the expected semantic baseline: "
            f"expected {expected_corpus_sha256}, got {corpus_sha256}."
        )

    all_cases = case_loader(
        dataset_path,
        knowledge_base_path=knowledge_base_path,
    )
    cases = [case for case in all_cases if case.split == "dev"]
    if not cases:
        raise ValueError("No development cases found for semantic reranking.")

    documents = build_documents(knowledge_base)
    ids = build_ids(documents)
    metadatas = build_metadatas(knowledge_base)
    document_count = len(documents)
    effective_top_k = min(candidate_top_k, document_count)
    create_retriever = retriever_factory or ChromaRetriever
    retriever = create_retriever(
        documents=documents,
        ids=ids,
        metadatas=metadatas,
        embedding_model_name=model,
        collection_name=COLLECTION_NAME,
        top_k=effective_top_k,
    )

    comparisons: list[CaseComparison] = []
    for case in cases:
        candidates = _build_candidates(
            case=case,
            retrieval=retriever.retrieve(case.query),
            expected_count=effective_top_k,
        )
        scores = _score_candidates(
            case=case,
            candidates=candidates,
            scorer=scorer,
        )
        comparisons.append(
            _build_case_comparison(
                case=case,
                baseline=_baseline_ranking(candidates),
                reranked=_reranked_ranking(candidates, scores),
            )
        )

    metrics = _comparison_metrics(comparisons)
    if expected_baseline_metrics is not None:
        _assert_expected_baseline(
            metrics.baseline,
            expected_baseline_metrics,
        )

    report_provider = scorer_report_provider
    if report_provider is None:
        candidate_provider = getattr(scorer, "report", None)
        if callable(candidate_provider):
            report_provider = candidate_provider
    report = report_provider() if report_provider is not None else None
    if report is not None:
        _validate_reranker_report(
            report,
            expected_queries=len(comparisons),
            expected_pairs=len(comparisons) * effective_top_k,
        )

    return SemanticRerankingRun(
        metadata=RerankingMetadata(
            schema_version=RERANKING_SCHEMA_VERSION,
            baseline_commit=BASELINE_COMMIT,
            selected_split="dev",
            embedding_model=model,
            scorer_name=normalized_scorer_name,
            requested_top_k=candidate_top_k,
            effective_top_k=effective_top_k,
            corpus_sha256=corpus_sha256,
            expected_corpus_sha256=expected_corpus_sha256,
            document_count=document_count,
            dataset_schema_version=SEMANTIC_RETRIEVAL_DATASET_SCHEMA_VERSION,
            case_count=len(comparisons),
            reranker=report.configuration if report is not None else None,
            measurements=report.measurements if report is not None else None,
        ),
        metrics=metrics,
        confusion_groups=_confusion_group_metrics(comparisons),
        macro_metrics=_macro_metrics(comparisons),
        cases=comparisons,
    )


def save_semantic_reranking_run(
    run: SemanticRerankingRun,
    output_path: str | Path,
) -> Path:
    """Save the paired experimental artifact as strict UTF-8 JSON."""

    output = Path(output_path)
    if output.suffix.casefold() != ".json":
        raise ValueError("Output path must end in .json.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            run.to_dict(),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return output
