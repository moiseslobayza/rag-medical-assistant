from __future__ import annotations

import csv
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from .knowledge_base import load_knowledge_base, validate_knowledge_base


REQUIRED_EVALUATION_COLUMNS = frozenset(
    {
        "case_id",
        "query",
        "expected_faq_id",
        "intent",
        "confusion_group",
        "answerable",
        "split",
    }
)
VALID_SPLITS = frozenset({"dev", "test"})
ANSWERABLE_VALUES = {"true": True, "false": False}
SEMANTIC_RETRIEVAL_DATASET_SCHEMA_VERSION = "1.0"

EvaluationSplit = Literal["dev", "test"]


@dataclass(frozen=True)
class SemanticEvaluationCase:
    """A labeled query used to measure semantic retrieval quality."""

    case_id: str
    query: str
    expected_faq_id: str | None
    intent: str
    confusion_group: str | None
    answerable: bool
    split: EvaluationSplit


def build_faq_id(question: str) -> str:
    """Build an evaluation-only ID from a canonical knowledge-base question."""

    decomposed = unicodedata.normalize("NFKD", question)
    without_accents = "".join(
        character
        for character in decomposed
        if not unicodedata.combining(character)
    )
    slug = re.sub(r"[^a-z0-9]+", "_", without_accents.casefold()).strip("_")
    if not slug:
        raise ValueError("A knowledge-base question cannot produce an empty FAQ ID.")
    return f"faq_{slug}"


def _load_available_faq_ids(knowledge_base_path: str | Path) -> frozenset[str]:
    knowledge_base = validate_knowledge_base(
        load_knowledge_base(knowledge_base_path)
    )
    faq_ids = [build_faq_id(question) for question in knowledge_base["pregunta"]]

    duplicate_ids = sorted(
        faq_id for faq_id, count in Counter(faq_ids).items() if count > 1
    )
    if duplicate_ids:
        duplicates = ", ".join(duplicate_ids)
        raise ValueError(
            "Knowledge-base questions generate duplicate FAQ IDs: "
            f"{duplicates}"
        )

    return frozenset(faq_ids)


def _required_value(
    row: dict[str, str | None],
    field: str,
    row_number: int,
) -> str:
    value = row.get(field)
    if value is None or not value.strip():
        raise ValueError(
            f"Missing required value '{field}' in evaluation row {row_number}."
        )
    return value.strip()


def _query_key(query: str) -> str:
    compact = " ".join(query.split())
    return unicodedata.normalize("NFKC", compact).casefold()


def load_semantic_retrieval_cases(
    path: str | Path,
    *,
    knowledge_base_path: str | Path,
) -> list[SemanticEvaluationCase]:
    """Load and validate semantic cases without constructing ML integrations."""

    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {dataset_path}")

    with dataset_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        fieldnames = reader.fieldnames or []
        duplicate_columns = sorted(
            name for name, count in Counter(fieldnames).items() if count > 1
        )
        if duplicate_columns:
            duplicates = ", ".join(duplicate_columns)
            raise ValueError(f"Duplicate evaluation columns: {duplicates}")

        missing_columns = REQUIRED_EVALUATION_COLUMNS - set(fieldnames)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"Missing evaluation columns: {missing}")

        unexpected_columns = set(fieldnames) - REQUIRED_EVALUATION_COLUMNS
        if unexpected_columns:
            unexpected = ", ".join(sorted(unexpected_columns))
            raise ValueError(f"Unexpected evaluation columns: {unexpected}")

        raw_rows: list[tuple[int, dict[str, str | None]]] = []
        for row_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(
                    f"Malformed evaluation row {row_number}: too many values."
                )
            raw_rows.append((row_number, row))

    if not raw_rows:
        raise ValueError("The evaluation dataset contains no cases.")

    available_faq_ids = _load_available_faq_ids(knowledge_base_path)
    cases: list[SemanticEvaluationCase] = []
    case_ids: set[str] = set()
    query_keys: set[str] = set()

    for row_number, row in raw_rows:
        case_id = _required_value(row, "case_id", row_number)
        case_id_key = case_id.casefold()
        if case_id_key in case_ids:
            raise ValueError(f"Duplicate case_id: {case_id}")
        case_ids.add(case_id_key)

        query = _required_value(row, "query", row_number)
        query_key = _query_key(query)
        if query_key in query_keys:
            raise ValueError(f"Duplicate query in evaluation row {row_number}.")
        query_keys.add(query_key)

        intent = _required_value(row, "intent", row_number)
        answerable_value = _required_value(row, "answerable", row_number).casefold()
        if answerable_value not in ANSWERABLE_VALUES:
            raise ValueError(
                f"Invalid answerable value in evaluation row {row_number}: "
                f"{answerable_value}. Expected true or false."
            )
        answerable = ANSWERABLE_VALUES[answerable_value]

        split_value = _required_value(row, "split", row_number).casefold()
        if split_value not in VALID_SPLITS:
            raise ValueError(
                f"Invalid split in evaluation row {row_number}: {split_value}. "
                "Expected dev or test."
            )

        raw_expected_faq_id = (row.get("expected_faq_id") or "").strip()
        if answerable:
            if not raw_expected_faq_id:
                raise ValueError(
                    "Answerable evaluation cases require expected_faq_id "
                    f"in row {row_number}."
                )
            if raw_expected_faq_id not in available_faq_ids:
                raise ValueError(
                    f"Unknown expected_faq_id in evaluation row {row_number}: "
                    f"{raw_expected_faq_id}"
                )
            expected_faq_id: str | None = raw_expected_faq_id
        else:
            if raw_expected_faq_id:
                raise ValueError(
                    "Unanswerable evaluation cases cannot define expected_faq_id "
                    f"in row {row_number}."
                )
            expected_faq_id = None

        confusion_group = (row.get("confusion_group") or "").strip() or None
        cases.append(
            SemanticEvaluationCase(
                case_id=case_id,
                query=query,
                expected_faq_id=expected_faq_id,
                intent=intent,
                confusion_group=confusion_group,
                answerable=answerable,
                split=cast(EvaluationSplit, split_value),
            )
        )

    return cases


def load_semantic_evaluation_cases(
    path: str | Path,
    *,
    knowledge_base_path: str | Path,
) -> list[SemanticEvaluationCase]:
    """Backward-compatible name for the versioned semantic case loader."""

    return load_semantic_retrieval_cases(
        path,
        knowledge_base_path=knowledge_base_path,
    )
