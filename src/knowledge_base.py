from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Collection, Sequence
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = frozenset(
    {
        "faq_id",
        "intent",
        "category",
        "question",
        "aliases",
        "answer",
    }
)
VALID_INTENTS = frozenset(
    {
        "appointment_booking",
        "office_hours",
        "office_location",
        "insurance_coverage",
        "private_care",
        "appointment_cancellation",
        "appointment_rescheduling",
        "appointment_booking_requirements",
        "emergency_guidance",
        "prescription_request",
        "medical_certificate",
        "consultation_duration",
        "appointment_late_arrival",
        "consultation_preparation",
        "consultation_companion",
        "pediatric_eligibility",
        "payment_methods",
        "invoice_request",
        "test_results_review",
        "appointment_confirmation",
    }
)
VALID_CATEGORIES = frozenset(
    {
        "appointments",
        "office_information",
        "coverage_and_payments",
        "emergency_guidance",
        "clinical_documents_and_follow_up",
        "consultation_policy",
    }
)
FAQ_ID_PATTERN = re.compile(r"^faq_[a-z0-9]+(?:_[a-z0-9]+)*$")


def load_knowledge_base(path: str | Path) -> pd.DataFrame:
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Knowledge base not found: {csv_path}")

    return pd.read_csv(csv_path)


def validate_knowledge_base(
    knowledge_base: pd.DataFrame,
    *,
    required_columns: Collection[str] = REQUIRED_COLUMNS,
) -> pd.DataFrame:
    missing_columns = set(required_columns) - set(knowledge_base.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required columns: {missing}")

    unexpected_columns = set(knowledge_base.columns) - set(required_columns)
    if unexpected_columns:
        unexpected = ", ".join(sorted(unexpected_columns))
        raise ValueError(f"Unexpected knowledge-base columns: {unexpected}")

    validated = knowledge_base.copy()
    validated = validated.dropna(subset=["question", "answer"])
    validated["question"] = validated["question"].astype(str).str.strip()
    validated["answer"] = validated["answer"].astype(str).str.strip()
    validated = validated[
        (validated["question"] != "") & (validated["answer"] != "")
    ].reset_index(drop=True)

    if validated.empty:
        raise ValueError("The knowledge base contains no valid records.")

    for field in ("faq_id", "intent", "category"):
        missing_rows = validated[field].isna()
        if missing_rows.any():
            row_number = int(missing_rows.idxmax()) + 2
            raise ValueError(
                f"Missing required value '{field}' in knowledge-base row "
                f"{row_number}."
            )
        validated[field] = validated[field].astype(str).str.strip()
        empty_rows = validated[field] == ""
        if empty_rows.any():
            row_number = int(empty_rows.idxmax()) + 2
            raise ValueError(
                f"Missing required value '{field}' in knowledge-base row "
                f"{row_number}."
            )

    invalid_faq_ids = [
        faq_id
        for faq_id in validated["faq_id"]
        if FAQ_ID_PATTERN.fullmatch(faq_id) is None
    ]
    if invalid_faq_ids:
        raise ValueError(f"Invalid faq_id: {invalid_faq_ids[0]}")

    duplicated_faq_ids = validated["faq_id"].str.casefold().duplicated(keep=False)
    if duplicated_faq_ids.any():
        duplicate = validated.loc[duplicated_faq_ids, "faq_id"].iloc[0]
        raise ValueError(f"Duplicate faq_id: {duplicate}")

    invalid_intents = sorted(set(validated["intent"]) - VALID_INTENTS)
    if invalid_intents:
        raise ValueError(f"Invalid intent: {invalid_intents[0]}")

    invalid_categories = sorted(set(validated["category"]) - VALID_CATEGORIES)
    if invalid_categories:
        raise ValueError(f"Invalid category: {invalid_categories[0]}")

    question_keys = validated["question"].map(_text_key)
    duplicated_questions = question_keys.duplicated(keep=False)
    if duplicated_questions.any():
        duplicate = validated.loc[duplicated_questions, "question"].iloc[0]
        raise ValueError(f"Duplicate canonical question: {duplicate}")

    parsed_aliases: list[tuple[str, ...]] = []
    aliases_seen_globally: set[str] = set()
    canonical_question_keys = set(question_keys)
    for row_index, row in validated.iterrows():
        aliases = _parse_aliases(row["aliases"], row_index + 2)
        alias_keys: set[str] = set()
        for alias in aliases:
            alias_key = _text_key(alias)
            if alias_key in alias_keys:
                raise ValueError(
                    f"Duplicate alias in knowledge-base row {row_index + 2}: "
                    f"{alias}"
                )
            if alias_key in aliases_seen_globally:
                raise ValueError(f"Duplicate alias across FAQs: {alias}")
            if alias_key in canonical_question_keys:
                raise ValueError(f"Alias duplicates a canonical question: {alias}")
            alias_keys.add(alias_key)
            aliases_seen_globally.add(alias_key)
        parsed_aliases.append(aliases)
    validated["aliases"] = parsed_aliases

    return validated


def _text_key(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value)
    without_accents = "".join(
        character
        for character in decomposed
        if not unicodedata.combining(character)
    )
    words = re.sub(r"[^a-z0-9]+", " ", without_accents.casefold())
    return " ".join(words.split())


def _parse_aliases(value: object, row_number: int) -> tuple[str, ...]:
    if not isinstance(value, str):
        raise ValueError(
            f"Invalid aliases JSON in knowledge-base row {row_number}."
        )
    try:
        raw_aliases = json.loads(value)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid aliases JSON in knowledge-base row {row_number}."
        ) from error
    if not isinstance(raw_aliases, list) or any(
        not isinstance(alias, str) for alias in raw_aliases
    ):
        raise ValueError(
            f"Aliases must be a JSON array of strings in knowledge-base row "
            f"{row_number}."
        )

    aliases: list[str] = []
    for alias in raw_aliases:
        normalized = unicodedata.normalize("NFC", " ".join(alias.split()))
        if not normalized:
            raise ValueError(
                f"Aliases cannot contain empty values in knowledge-base row "
                f"{row_number}."
            )
        aliases.append(normalized)
    return tuple(aliases)


def build_documents(knowledge_base: pd.DataFrame) -> list[str]:
    return [
        f"Pregunta frecuente: {row.question}\nRespuesta: {row.answer}"
        for row in knowledge_base.itertuples(index=False)
    ]


def build_ids(documents: Sequence[str]) -> list[str]:
    return [f"doc_{index}" for index in range(len(documents))]


def build_metadatas(knowledge_base: pd.DataFrame) -> list[dict[str, str]]:
    return [
        {
            "faq_id": str(row.faq_id),
            "intent": str(row.intent),
            "category": str(row.category),
            "pregunta_original": str(row.question),
            "respuesta_original": str(row.answer),
        }
        for row in knowledge_base.itertuples(index=False)
    ]
