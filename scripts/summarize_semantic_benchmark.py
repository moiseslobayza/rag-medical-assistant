from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


VALID_SPLITS = ("dev", "test")
VALID_SPLIT_SELECTIONS = (*VALID_SPLITS, "all")
CORPUS_HASH_PATTERN = re.compile(r"[0-9a-f]{64}")
METRIC_FIELDS = (
    "recall_at_1",
    "recall_at_3",
    "recall_at_5",
    "recall_at_10",
    "mrr_at_10",
)
CASE_FIELDS = frozenset(
    {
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
    }
)
RANKING_FIELDS = frozenset(
    {
        "case_id",
        "rank",
        "retrieved_faq_id",
        "retrieved_question",
        "distance",
        "similarity",
        "is_expected_target",
    }
)
METRIC_ROW_FIELDS = frozenset(
    {"model", "split", *METRIC_FIELDS, "answerable_cases", "misses"}
)
METADATA_FIELDS = frozenset(
    {
        "model",
        "requested_top_k",
        "effective_top_k",
        "corpus_sha256",
        "document_count",
        "dataset_schema_version",
        "selected_split",
    }
)


class ArtifactValidationError(ValueError):
    """Raised when a benchmark artifact violates its public schema."""


@dataclass(frozen=True)
class MetricSummary:
    split: str
    recall_at_1: float | None
    recall_at_3: float | None
    recall_at_5: float | None
    recall_at_10: float | None
    mrr_at_10: float | None
    answerable_cases: int
    misses: int


@dataclass(frozen=True)
class BenchmarkSummary:
    model: str
    selected_split: str
    requested_top_k: int
    effective_top_k: int
    corpus_sha256: str
    metrics: tuple[MetricSummary, ...]


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ArtifactValidationError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ArtifactValidationError(f"Non-finite JSON number: {value}")


def _mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ArtifactValidationError(f"{label} must be a JSON object.")
    return value


def _list(value: object, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise ArtifactValidationError(f"{label} must be a JSON array.")
    return value


def _fields(
    row: Mapping[str, Any],
    required: frozenset[str],
    label: str,
) -> None:
    missing = sorted(required - row.keys())
    if missing:
        raise ArtifactValidationError(
            f"{label} is missing fields: {', '.join(missing)}"
        )


def _text(row: Mapping[str, Any], field: str, label: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ArtifactValidationError(f"{label}.{field} must be a non-empty string.")
    return value


def _integer(
    row: Mapping[str, Any],
    field: str,
    label: str,
    *,
    minimum: int = 0,
) -> int:
    value = row.get(field)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ArtifactValidationError(
            f"{label}.{field} must be an integer greater than or equal to {minimum}."
        )
    return value


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ArtifactValidationError(f"{label} must be a finite number.")
    result = float(value)
    if not math.isfinite(result):
        raise ArtifactValidationError(f"{label} must be a finite number.")
    return result


def _same_number(actual: object, expected: float | None, label: str) -> None:
    if expected is None:
        if actual is not None:
            raise ArtifactValidationError(f"{label} must be null.")
        return
    if not math.isclose(
        _number(actual, label),
        expected,
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise ArtifactValidationError(f"{label} is inconsistent.")


def _load_json(path: Path) -> Mapping[str, Any]:
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ArtifactValidationError(f"Invalid JSON: {error}") from error
    return _mapping(payload, "artifact")


def _validate_cases(
    raw_cases: object,
    selected_split: str,
) -> dict[str, Mapping[str, Any]]:
    cases: dict[str, Mapping[str, Any]] = {}
    for index, raw_case in enumerate(_list(raw_cases, "case_results")):
        label = f"case_results[{index}]"
        case = _mapping(raw_case, label)
        _fields(case, CASE_FIELDS, label)
        case_id = _text(case, "case_id", label)
        if case_id in cases:
            raise ArtifactValidationError(f"Duplicate case result: {case_id}")
        split = _text(case, "split", label)
        if split not in VALID_SPLITS:
            raise ArtifactValidationError(f"Unknown case split: {split}")
        if selected_split in VALID_SPLITS and split != selected_split:
            raise ArtifactValidationError(f"{label}.split does not match selected_split.")
        cases[case_id] = case
    if not cases:
        raise ArtifactValidationError("case_results cannot be empty.")
    return cases


def _validate_rankings(
    raw_rankings: object,
    cases: Mapping[str, Mapping[str, Any]],
    effective_top_k: int,
) -> dict[str, list[Mapping[str, Any]]]:
    grouped = {case_id: [] for case_id in cases}
    for index, raw_ranking in enumerate(_list(raw_rankings, "rankings")):
        label = f"rankings[{index}]"
        ranking = _mapping(raw_ranking, label)
        _fields(ranking, RANKING_FIELDS, label)
        case_id = _text(ranking, "case_id", label)
        if case_id not in grouped:
            raise ArtifactValidationError(f"Unknown ranking case_id: {case_id}")
        _text(ranking, "retrieved_faq_id", label)
        _text(ranking, "retrieved_question", label)
        _integer(ranking, "rank", label, minimum=1)
        distance = _number(ranking.get("distance"), f"{label}.distance")
        similarity = _number(ranking.get("similarity"), f"{label}.similarity")
        if not math.isclose(similarity, 1.0 - distance, abs_tol=1e-12):
            raise ArtifactValidationError(
                f"{label}.similarity must equal 1 - distance."
            )
        grouped[case_id].append(ranking)

    expected_ranks = list(range(1, effective_top_k + 1))
    for case_id, rankings in grouped.items():
        if [row["rank"] for row in rankings] != expected_ranks:
            raise ArtifactValidationError(
                f"Incomplete or unordered ranking for case_id: {case_id}"
            )
    return grouped


def _validate_case_contracts(
    cases: Mapping[str, Mapping[str, Any]],
    rankings: Mapping[str, list[Mapping[str, Any]]],
) -> None:
    cutoffs = (("hit_at_1", 1), ("hit_at_3", 3), ("hit_at_5", 5), ("hit_at_10", 10))
    for case_id, case in cases.items():
        label = f"case_results[{case_id}]"
        rows = rankings[case_id]
        expected_faq_id = case.get("expected_faq_id")
        if expected_faq_id is not None and (
            not isinstance(expected_faq_id, str) or not expected_faq_id.strip()
        ):
            raise ArtifactValidationError(
                f"{label}.expected_faq_id must be a non-empty string or null."
            )

        expected_rank = None
        for row in rows:
            target = (
                None
                if expected_faq_id is None
                else row["retrieved_faq_id"] == expected_faq_id
            )
            if row.get("is_expected_target") is not target:
                raise ArtifactValidationError(
                    f"Ranking target indicator is inconsistent for case_id: {case_id}"
                )
            if target is True:
                expected_rank = int(row["rank"])

        if case.get("expected_rank") != expected_rank:
            raise ArtifactValidationError(
                f"{label}.expected_rank is inconsistent with rankings."
            )
        for field, cutoff in cutoffs:
            expected_hit = (
                None
                if expected_faq_id is None
                else expected_rank is not None and expected_rank <= cutoff
            )
            if case.get(field) is not expected_hit:
                raise ArtifactValidationError(f"{label}.{field} is inconsistent.")
        expected_reciprocal_rank = (
            None
            if expected_faq_id is None
            else 1.0 / expected_rank
            if expected_rank
            else 0.0
        )
        _same_number(
            case.get("reciprocal_rank"),
            expected_reciprocal_rank,
            f"{label}.reciprocal_rank",
        )

        top1_distance = float(rows[0]["distance"])
        top1_similarity = float(rows[0]["similarity"])
        margin = (
            top1_similarity - float(rows[1]["similarity"])
            if len(rows) >= 2
            else None
        )
        _same_number(case.get("top1_distance"), top1_distance, f"{label}.top1_distance")
        _same_number(
            case.get("top1_similarity"),
            top1_similarity,
            f"{label}.top1_similarity",
        )
        _same_number(
            case.get("top1_top2_margin"),
            margin,
            f"{label}.top1_top2_margin",
        )


def _derive_metrics(
    cases: Mapping[str, Mapping[str, Any]],
) -> tuple[MetricSummary, ...]:
    summaries: list[MetricSummary] = []
    for split in VALID_SPLITS:
        split_cases = [case for case in cases.values() if case["split"] == split]
        if not split_cases:
            continue
        answerable = [case for case in split_cases if case["expected_faq_id"] is not None]
        total = len(answerable)

        def recall(field: str) -> float | None:
            return (
                sum(bool(case[field]) for case in answerable) / total
                if total
                else None
            )

        summaries.append(
            MetricSummary(
                split=split,
                recall_at_1=recall("hit_at_1"),
                recall_at_3=recall("hit_at_3"),
                recall_at_5=recall("hit_at_5"),
                recall_at_10=recall("hit_at_10"),
                mrr_at_10=(
                    sum(
                        float(case["reciprocal_rank"])
                        if case["hit_at_10"]
                        else 0.0
                        for case in answerable
                    )
                    / total
                    if total
                    else None
                ),
                answerable_cases=total,
                misses=sum(not bool(case["hit_at_10"]) for case in answerable),
            )
        )
    return tuple(summaries)


def _validate_metric_rows(
    raw_metrics: object,
    expected: tuple[MetricSummary, ...],
    model: str,
) -> None:
    rows = _list(raw_metrics, "metrics")
    if len(rows) != len(expected):
        raise ArtifactValidationError("Metrics splits do not match case_results.")
    for index, (raw_row, summary) in enumerate(zip(rows, expected)):
        label = f"metrics[{index}]"
        row = _mapping(raw_row, label)
        _fields(row, METRIC_ROW_FIELDS, label)
        if _text(row, "model", label) != model or row.get("split") != summary.split:
            raise ArtifactValidationError(f"{label} model or split is inconsistent.")
        if (
            _integer(row, "answerable_cases", label) != summary.answerable_cases
            or _integer(row, "misses", label) != summary.misses
        ):
            raise ArtifactValidationError(
                f"Aggregate counts are inconsistent for split: {summary.split}"
            )
        for field in METRIC_FIELDS:
            try:
                _same_number(
                    row.get(field),
                    getattr(summary, field),
                    f"Aggregate {field}",
                )
            except ArtifactValidationError as error:
                raise ArtifactValidationError(
                    f"Aggregate {field} is inconsistent for split: {summary.split}"
                ) from error


def load_benchmark_summary(
    path: str | Path,
    *,
    expected_model: str | None = None,
    expected_split: str | None = None,
    expected_top_k: int | None = None,
) -> BenchmarkSummary:
    root = _load_json(Path(path))
    _fields(
        root,
        frozenset({"metadata", "metrics", "case_results", "rankings"}),
        "artifact",
    )
    metadata = _mapping(root["metadata"], "metadata")
    _fields(metadata, METADATA_FIELDS, "metadata")
    model = _text(metadata, "model", "metadata")
    selected_split = _text(metadata, "selected_split", "metadata")
    requested_top_k = _integer(metadata, "requested_top_k", "metadata", minimum=1)
    effective_top_k = _integer(metadata, "effective_top_k", "metadata", minimum=1)
    document_count = _integer(metadata, "document_count", "metadata", minimum=1)
    corpus_sha256 = _text(metadata, "corpus_sha256", "metadata")
    _text(metadata, "dataset_schema_version", "metadata")

    if selected_split not in VALID_SPLIT_SELECTIONS:
        raise ArtifactValidationError(f"Unknown selected_split: {selected_split}")
    if effective_top_k != min(requested_top_k, document_count):
        raise ArtifactValidationError("metadata.effective_top_k is inconsistent.")
    if CORPUS_HASH_PATTERN.fullmatch(corpus_sha256) is None:
        raise ArtifactValidationError(
            "metadata.corpus_sha256 must be 64 lowercase hexadecimal characters."
        )
    if expected_model is not None and model != expected_model:
        raise ArtifactValidationError(f"Expected model {expected_model}, found {model}.")
    if expected_split is not None and selected_split != expected_split:
        raise ArtifactValidationError(
            f"Expected split {expected_split}, found {selected_split}."
        )
    if expected_top_k is not None and requested_top_k != expected_top_k:
        raise ArtifactValidationError(
            f"Expected requested Top-K {expected_top_k}, found {requested_top_k}."
        )

    cases = _validate_cases(root["case_results"], selected_split)
    rankings = _validate_rankings(root["rankings"], cases, effective_top_k)
    _validate_case_contracts(cases, rankings)
    metrics = _derive_metrics(cases)
    _validate_metric_rows(root["metrics"], metrics, model)
    return BenchmarkSummary(
        model=model,
        selected_split=selected_split,
        requested_top_k=requested_top_k,
        effective_top_k=effective_top_k,
        corpus_sha256=corpus_sha256,
        metrics=metrics,
    )


def _format_metric(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6f}"


def format_benchmark_summary(summary: BenchmarkSummary) -> str:
    return "\n".join(
        "Semantic retrieval benchmark"
        f" | model={summary.model}"
        f" | split={metrics.split}"
        f" | Recall@1={_format_metric(metrics.recall_at_1)}"
        f" | Recall@3={_format_metric(metrics.recall_at_3)}"
        f" | Recall@5={_format_metric(metrics.recall_at_5)}"
        f" | Recall@10={_format_metric(metrics.recall_at_10)}"
        f" | MRR@10={_format_metric(metrics.mrr_at_10)}"
        f" | misses={metrics.misses}"
        f" | corpus_sha256={summary.corpus_sha256}"
        for metrics in summary.metrics
    )


def _positive_integer(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be greater than or equal to 1")
    return parsed


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate and summarize a semantic retrieval benchmark JSON."
    )
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--expected-model", required=True)
    parser.add_argument(
        "--expected-split",
        choices=VALID_SPLIT_SELECTIONS,
        required=True,
    )
    parser.add_argument("--expected-top-k", type=_positive_integer, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_argument_parser().parse_args(argv)
    try:
        summary = load_benchmark_summary(
            arguments.artifact,
            expected_model=arguments.expected_model,
            expected_split=arguments.expected_split,
            expected_top_k=arguments.expected_top_k,
        )
    except (ArtifactValidationError, OSError) as error:
        print(f"Invalid semantic benchmark artifact: {error}", file=sys.stderr)
        return 1
    print(format_benchmark_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
