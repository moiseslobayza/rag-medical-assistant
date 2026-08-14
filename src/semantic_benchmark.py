from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Protocol, cast

from .evaluation_dataset import (
    SEMANTIC_RETRIEVAL_DATASET_SCHEMA_VERSION,
    SemanticEvaluationCase,
    load_semantic_retrieval_cases,
)
from .knowledge_base import (
    build_documents,
    build_ids,
    build_metadatas,
    load_knowledge_base,
    validate_knowledge_base,
)
from .retrieval import ChromaRetriever, RetrievalResult


BENCHMARK_CUTOFFS = (1, 3, 5, 10)
VALID_SPLIT_SELECTIONS = frozenset({"dev", "test", "all"})

SplitSelection = Literal["dev", "test", "all"]

CASE_RESULT_COLUMNS = (
    "case_id",
    "split",
    "intent",
    "confusion_group",
    "query",
    "expected_faq_id",
    "expected_rank",
    "hit_at_1",
    "hit_at_3",
    "hit_at_5",
    "hit_at_10",
    "reciprocal_rank",
    "top1_distance",
    "top1_similarity",
    "top1_top2_margin",
)
RANKING_COLUMNS = (
    "case_id",
    "rank",
    "retrieved_faq_id",
    "retrieved_question",
    "distance",
    "similarity",
    "is_expected_target",
)
METRICS_COLUMNS = (
    "model",
    "split",
    "recall_at_1",
    "recall_at_3",
    "recall_at_5",
    "recall_at_10",
    "mrr_at_10",
    "answerable_cases",
    "misses",
)
METADATA_COLUMNS = (
    "model",
    "requested_top_k",
    "effective_top_k",
    "corpus_sha256",
    "document_count",
    "dataset_schema_version",
    "selected_split",
)


class Retriever(Protocol):
    def retrieve(self, question: str) -> RetrievalResult: ...


RetrieverFactory = Callable[..., Retriever]


@dataclass(frozen=True)
class BenchmarkMetadata:
    model: str
    requested_top_k: int
    effective_top_k: int
    corpus_sha256: str
    document_count: int
    dataset_schema_version: str
    selected_split: SplitSelection


@dataclass(frozen=True)
class CaseBenchmarkResult:
    case_id: str
    split: str
    intent: str
    confusion_group: str | None
    query: str
    expected_faq_id: str | None
    expected_rank: int | None
    hit_at_1: bool | None
    hit_at_3: bool | None
    hit_at_5: bool | None
    hit_at_10: bool | None
    reciprocal_rank: float | None
    top1_distance: float | None
    top1_similarity: float | None
    top1_top2_margin: float | None


@dataclass(frozen=True)
class RankingResult:
    case_id: str
    rank: int
    retrieved_faq_id: str
    retrieved_question: str
    distance: float
    similarity: float
    is_expected_target: bool | None


@dataclass(frozen=True)
class SplitMetrics:
    model: str
    split: str
    recall_at_1: float | None
    recall_at_3: float | None
    recall_at_5: float | None
    recall_at_10: float | None
    mrr_at_10: float | None
    answerable_cases: int
    misses: int


@dataclass(frozen=True)
class SemanticBenchmarkRun:
    metadata: BenchmarkMetadata
    metrics: list[SplitMetrics]
    case_results: list[CaseBenchmarkResult]
    rankings: list[RankingResult]

    def to_dict(self) -> dict[str, object]:
        return {
            "metadata": asdict(self.metadata),
            "metrics": [asdict(row) for row in self.metrics],
            "case_results": [asdict(row) for row in self.case_results],
            "rankings": [asdict(row) for row in self.rankings],
        }


def compute_corpus_sha256(
    faq_ids: Sequence[str],
    questions: Sequence[str],
    answers: Sequence[str],
) -> str:
    """Hash the ordered semantic corpus using a platform-neutral encoding."""

    if len({len(faq_ids), len(questions), len(answers)}) != 1:
        raise ValueError(
            "Corpus FAQ IDs, questions and answers must have the same length."
        )
    if not faq_ids:
        raise ValueError("The corpus must contain at least one document.")

    records = [
        {
            "faq_id": str(faq_id),
            "question": str(question),
            "answer": str(answer),
        }
        for faq_id, question, answer in zip(faq_ids, questions, answers)
    ]
    payload = json.dumps(
        records,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _select_cases(
    cases: Sequence[SemanticEvaluationCase],
    split: str,
) -> tuple[list[SemanticEvaluationCase], SplitSelection]:
    normalized_split = split.casefold()
    if normalized_split not in VALID_SPLIT_SELECTIONS:
        raise ValueError("split must be one of: dev, test, all.")

    selected_split = cast(SplitSelection, normalized_split)
    selected = [
        case
        for case in cases
        if selected_split == "all" or case.split == selected_split
    ]
    if not selected:
        raise ValueError(f"No evaluation cases found for split: {selected_split}")
    return selected, selected_split


def _build_ranking_rows(
    case: SemanticEvaluationCase,
    retrieval: RetrievalResult,
    effective_top_k: int,
) -> list[RankingResult]:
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
    if result_count != effective_top_k:
        raise ValueError(
            "Retriever returned an incomplete ranking for case "
            f"{case.case_id}: expected {effective_top_k}, got {result_count}."
        )

    ranking: list[RankingResult] = []
    for rank, (metadata, raw_distance) in enumerate(
        zip(retrieval.metadatas, retrieval.distances),
        start=1,
    ):
        if rank > effective_top_k:
            break
        question = str(metadata.get("pregunta_original", "")).strip()
        if not question:
            raise ValueError(
                "Retriever metadata must include pregunta_original for case: "
                f"{case.case_id}"
            )
        retrieved_faq_id = str(metadata.get("faq_id", "")).strip()
        if not retrieved_faq_id:
            raise ValueError(
                "Retriever metadata must include faq_id for case: "
                f"{case.case_id}"
            )

        distance = float(raw_distance)
        if not math.isfinite(distance):
            raise ValueError(
                f"Retriever returned a non-finite distance for case: {case.case_id}"
            )
        ranking.append(
            RankingResult(
                case_id=case.case_id,
                rank=rank,
                retrieved_faq_id=retrieved_faq_id,
                retrieved_question=question,
                distance=distance,
                similarity=1.0 - distance,
                is_expected_target=(
                    None
                    if case.expected_faq_id is None
                    else retrieved_faq_id == case.expected_faq_id
                ),
            )
        )
    return ranking


def _build_case_result(
    case: SemanticEvaluationCase,
    ranking: Sequence[RankingResult],
) -> CaseBenchmarkResult:
    answerable = case.expected_faq_id is not None
    expected_rank = next(
        (row.rank for row in ranking if row.is_expected_target is True),
        None,
    )

    def hit_at(cutoff: int) -> bool | None:
        if not answerable:
            return None
        return expected_rank is not None and expected_rank <= cutoff

    top1_distance = ranking[0].distance if ranking else None
    top1_similarity = ranking[0].similarity if ranking else None
    margin = (
        ranking[0].similarity - ranking[1].similarity
        if len(ranking) >= 2
        else None
    )
    reciprocal_rank = None
    if answerable:
        reciprocal_rank = (
            1.0 / expected_rank
            if expected_rank is not None
            else 0.0
        )

    return CaseBenchmarkResult(
        case_id=case.case_id,
        split=case.split,
        intent=case.intent,
        confusion_group=case.confusion_group,
        query=case.query,
        expected_faq_id=case.expected_faq_id,
        expected_rank=expected_rank,
        hit_at_1=hit_at(1),
        hit_at_3=hit_at(3),
        hit_at_5=hit_at(5),
        hit_at_10=hit_at(10),
        reciprocal_rank=reciprocal_rank,
        top1_distance=top1_distance,
        top1_similarity=top1_similarity,
        top1_top2_margin=margin,
    )


def _summarize(
    case_results: Sequence[CaseBenchmarkResult],
    model: str,
) -> list[SplitMetrics]:
    metrics: list[SplitMetrics] = []
    for split in ("dev", "test"):
        answerable = [
            row
            for row in case_results
            if row.split == split and row.expected_faq_id is not None
        ]
        if not answerable and not any(row.split == split for row in case_results):
            continue

        total = len(answerable)

        def recall(field: str) -> float | None:
            if total == 0:
                return None
            return sum(bool(getattr(row, field)) for row in answerable) / total

        metrics.append(
            SplitMetrics(
                model=model,
                split=split,
                recall_at_1=recall("hit_at_1"),
                recall_at_3=recall("hit_at_3"),
                recall_at_5=recall("hit_at_5"),
                recall_at_10=recall("hit_at_10"),
                mrr_at_10=(
                    sum(
                        float(row.reciprocal_rank)
                        if row.hit_at_10
                        else 0.0
                        for row in answerable
                    )
                    / total
                    if total
                    else None
                ),
                answerable_cases=total,
                misses=sum(not row.hit_at_10 for row in answerable),
            )
        )
    return metrics


def run_semantic_retrieval_benchmark(
    *,
    dataset_path: str | Path,
    knowledge_base_path: str | Path,
    embedding_model: str,
    max_top_k: int = 10,
    split: str = "all",
    retriever_factory: RetrieverFactory | None = None,
) -> SemanticBenchmarkRun:
    """Run the versioned semantic benchmark against an injectable retriever."""

    model = embedding_model.strip()
    if not model:
        raise ValueError("embedding_model cannot be empty.")
    if isinstance(max_top_k, bool) or not isinstance(max_top_k, int):
        raise ValueError("max_top_k must be an integer.")
    if max_top_k < max(BENCHMARK_CUTOFFS):
        raise ValueError("max_top_k must be greater than or equal to 10.")

    all_cases = load_semantic_retrieval_cases(
        dataset_path,
        knowledge_base_path=knowledge_base_path,
    )
    cases, selected_split = _select_cases(all_cases, split)

    knowledge_base = validate_knowledge_base(
        load_knowledge_base(knowledge_base_path)
    )
    documents = build_documents(knowledge_base)
    ids = build_ids(documents)
    metadatas = build_metadatas(knowledge_base)
    document_count = len(documents)
    effective_top_k = min(max_top_k, document_count)

    create_retriever = retriever_factory or ChromaRetriever
    retriever = create_retriever(
        documents=documents,
        ids=ids,
        metadatas=metadatas,
        embedding_model_name=model,
        collection_name="semantic_retrieval_benchmark",
        top_k=effective_top_k,
    )

    metadata = BenchmarkMetadata(
        model=model,
        requested_top_k=max_top_k,
        effective_top_k=effective_top_k,
        corpus_sha256=compute_corpus_sha256(
            knowledge_base["faq_id"].astype(str).tolist(),
            knowledge_base["question"].astype(str).tolist(),
            knowledge_base["answer"].astype(str).tolist(),
        ),
        document_count=document_count,
        dataset_schema_version=SEMANTIC_RETRIEVAL_DATASET_SCHEMA_VERSION,
        selected_split=selected_split,
    )

    case_results: list[CaseBenchmarkResult] = []
    rankings: list[RankingResult] = []
    for case in cases:
        case_ranking = _build_ranking_rows(
            case,
            retriever.retrieve(case.query),
            effective_top_k,
        )
        rankings.extend(case_ranking)
        case_results.append(_build_case_result(case, case_ranking))

    return SemanticBenchmarkRun(
        metadata=metadata,
        metrics=_summarize(case_results, model),
        case_results=case_results,
        rankings=rankings,
    )


def _write_csv(
    path: Path,
    columns: Sequence[str],
    rows: Sequence[dict[str, object]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def save_semantic_benchmark(
    run: SemanticBenchmarkRun,
    output_path: str | Path,
) -> list[Path]:
    """Save one JSON document or a four-file CSV bundle."""

    output = Path(output_path)
    suffix = output.suffix.casefold()
    if suffix not in {".json", ".csv"}:
        raise ValueError("Output path must end in .json or .csv.")

    output.parent.mkdir(parents=True, exist_ok=True)

    if suffix == ".json":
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
        return [output]

    prefix = output.with_suffix("")
    paths = {
        "metadata": prefix.with_name(f"{prefix.name}_metadata.csv"),
        "metrics": prefix.with_name(f"{prefix.name}_metrics.csv"),
        "case_results": prefix.with_name(f"{prefix.name}_case_results.csv"),
        "rankings": prefix.with_name(f"{prefix.name}_rankings.csv"),
    }
    _write_csv(
        paths["metadata"],
        METADATA_COLUMNS,
        [asdict(run.metadata)],
    )
    _write_csv(
        paths["metrics"],
        METRICS_COLUMNS,
        [asdict(row) for row in run.metrics],
    )
    _write_csv(
        paths["case_results"],
        CASE_RESULT_COLUMNS,
        [asdict(row) for row in run.case_results],
    )
    _write_csv(
        paths["rankings"],
        RANKING_COLUMNS,
        [asdict(row) for row in run.rankings],
    )
    return list(paths.values())


def _max_top_k(value: str) -> int:
    try:
        top_k = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if top_k < max(BENCHMARK_CUTOFFS):
        raise argparse.ArgumentTypeError("must be greater than or equal to 10")
    return top_k


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the versioned semantic retrieval benchmark against "
            "ChromaRetriever."
        )
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Exact Sentence Transformers embedding model name.",
    )
    parser.add_argument(
        "--max-top-k",
        type=_max_top_k,
        default=10,
        help="Maximum retrieval depth (minimum: 10; default: 10).",
    )
    parser.add_argument(
        "--split",
        choices=("dev", "test", "all"),
        default="all",
        help="Dataset split to run; all evaluates dev and test (default: all).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/evaluation/semantic_retrieval_cases.csv"),
        help="Path to the versioned semantic cases CSV.",
    )
    parser.add_argument(
        "--knowledge-base",
        type=Path,
        default=Path("data/knowledge_base.csv"),
        help="Path to the shared knowledge-base CSV.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help=(
            "Output .json path or .csv bundle prefix. CSV writes four sibling "
            "tables."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_argument_parser().parse_args(argv)
    run = run_semantic_retrieval_benchmark(
        dataset_path=arguments.dataset,
        knowledge_base_path=arguments.knowledge_base,
        embedding_model=arguments.model,
        max_top_k=arguments.max_top_k,
        split=arguments.split,
    )
    written_paths = save_semantic_benchmark(run, arguments.output)

    print(
        "Semantic retrieval benchmark completed: "
        f"model={run.metadata.model}, split={run.metadata.selected_split}, "
        f"top_k={run.metadata.effective_top_k}/"
        f"{run.metadata.requested_top_k}"
    )
    for path in written_paths:
        print(f"Saved: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
