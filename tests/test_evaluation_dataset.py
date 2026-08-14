from __future__ import annotations

import csv
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from src.evaluation_dataset import (
    SemanticEvaluationCase,
    build_faq_id,
    load_semantic_evaluation_cases,
)
from src.knowledge_base import load_knowledge_base, validate_knowledge_base


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "evaluation" / "semantic_retrieval_cases.csv"
KNOWLEDGE_BASE_PATH = PROJECT_ROOT / "data" / "knowledge_base.csv"
EVALUATION_FIELDS = [
    "case_id",
    "query",
    "expected_faq_id",
    "intent",
    "confusion_group",
    "answerable",
    "split",
]
NOTEBOOK_CASES = [
    (
        "Necesito cambiar la fecha de mi cita, ¿qué hago?",
        "¿Puedo reprogramar mi turno?",
    ),
    (
        "¿Qué información tengo que mandar para reservar una consulta?",
        "¿Qué datos necesito para pedir un turno?",
    ),
    (
        "Tengo una emergencia, ¿me pueden atender ahora?",
        "¿Atienden urgencias?",
    ),
    (
        "¿Aceptan pacientes sin cobertura médica?",
        "¿Puedo atenderme de forma particular?",
    ),
    (
        "¿Puedo mandar mis análisis por WhatsApp para que los revisen?",
        "¿Puedo consultar resultados de estudios por WhatsApp?",
    ),
    (
        "¿Con qué medios puedo abonar la consulta?",
        "¿Cuáles son las formas de pago?",
    ),
    (
        "¿Qué sucede si aparezco después de la hora acordada?",
        "¿Qué pasa si llego tarde al turno?",
    ),
    (
        "¿Conviene llevar análisis e informes que ya tengo?",
        "¿Debo llevar estudios anteriores?",
    ),
    (
        "¿Cómo aviso que finalmente voy a asistir a la cita?",
        "¿Cómo confirmo mi turno?",
    ),
    (
        "¿Me pueden emitir un comprobante por la atención?",
        "¿Entregan factura?",
    ),
]
EXPECTED_TEST_CASES = {
    "sem_appointment_rescheduling_001": (
        "Necesito cambiar la fecha de mi cita, ¿qué hago?",
        "faq_puedo_reprogramar_mi_turno",
        "appointment_rescheduling",
        "appointment_cancellation_rescheduling",
        True,
    ),
    "sem_emergency_care_001": (
        "Tengo una emergencia, ¿me pueden atender ahora?",
        "faq_atienden_urgencias",
        "emergency_care",
        None,
        True,
    ),
    "sem_study_results_001": (
        "¿Puedo mandar mis análisis por WhatsApp para que los revisen?",
        "faq_puedo_consultar_resultados_de_estudios_por_whatsapp",
        "study_results",
        None,
        True,
    ),
    "sem_late_arrival_001": (
        "¿Qué sucede si aparezco después de la hora acordada?",
        "faq_que_pasa_si_llego_tarde_al_turno",
        "late_arrival",
        None,
        True,
    ),
    "sem_appointment_confirmation_001": (
        "¿Cómo aviso que finalmente voy a asistir a la cita?",
        "faq_como_confirmo_mi_turno",
        "appointment_confirmation",
        None,
        True,
    ),
    "sem_appointment_cancellation_001": (
        "No voy a poder asistir y quiero dar de baja el turno, ¿cómo aviso?",
        "faq_como_hago_para_cancelar_un_turno",
        "appointment_cancellation",
        "appointment_cancellation_rescheduling",
        True,
    ),
}
VALID_ROW = {
    "case_id": "semantic_case_001",
    "query": "¿Puedo cambiar mi turno?",
    "expected_faq_id": "faq_puedo_reprogramar_mi_turno",
    "intent": "appointment_rescheduling",
    "confusion_group": "appointment_cancellation_rescheduling",
    "answerable": "true",
    "split": "dev",
}


def write_cases(
    path: Path,
    rows: list[dict[str, str]],
    *,
    fieldnames: list[str] = EVALUATION_FIELDS,
) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(
            [{field: row.get(field, "") for field in fieldnames} for row in rows]
        )
    return path


def load_cases(path: Path = DATASET_PATH) -> list[SemanticEvaluationCase]:
    return load_semantic_evaluation_cases(
        path,
        knowledge_base_path=KNOWLEDGE_BASE_PATH,
    )


def test_versioned_dataset_migrates_notebook_cases_in_order() -> None:
    cases = load_cases()

    assert len(cases) == 17
    assert [
        (case.query, case.expected_faq_id) for case in cases[:10]
    ] == [
        (query, build_faq_id(expected_question))
        for query, expected_question in NOTEBOOK_CASES
    ]


def test_versioned_dataset_has_expected_schema_and_current_coverage() -> None:
    with DATASET_PATH.open(encoding="utf-8", newline="") as handle:
        assert csv.DictReader(handle).fieldnames == EVALUATION_FIELDS

    cases = load_cases()
    knowledge_base = validate_knowledge_base(
        load_knowledge_base(KNOWLEDGE_BASE_PATH)
    )
    available_faq_ids = set(knowledge_base["faq_id"])
    covered_faq_ids = {case.expected_faq_id for case in cases}

    assert len(available_faq_ids) == 20
    assert len(covered_faq_ids) == 11
    assert covered_faq_ids <= available_faq_ids
    assert Counter(case.split for case in cases) == Counter(dev=11, test=6)
    assert len({case.intent for case in cases}) == 11
    assert all(case.answerable for case in cases)


def test_existing_test_split_cases_remain_unchanged() -> None:
    cases = load_cases()

    actual_test_cases = {
        case.case_id: (
            case.query,
            case.expected_faq_id,
            case.intent,
            case.confusion_group,
            case.answerable,
        )
        for case in cases
        if case.split == "test"
    }

    assert actual_test_cases == EXPECTED_TEST_CASES


def test_cancellation_rescheduling_confusion_group_is_covered_in_dev() -> None:
    cases = load_cases()

    confusion_cases = [
        case
        for case in cases
        if case.confusion_group == "appointment_cancellation_rescheduling"
    ]

    expected_targets = {
        "appointment_cancellation": "faq_como_hago_para_cancelar_un_turno",
        "appointment_rescheduling": "faq_puedo_reprogramar_mi_turno",
    }

    assert Counter(
        (case.split, case.intent) for case in confusion_cases
    ) == Counter(
        {
            ("dev", "appointment_cancellation"): 3,
            ("dev", "appointment_rescheduling"): 3,
            ("test", "appointment_cancellation"): 1,
            ("test", "appointment_rescheduling"): 1,
        }
    )
    assert {
        case.expected_faq_id for case in confusion_cases
    } == {
        "faq_como_hago_para_cancelar_un_turno",
        "faq_puedo_reprogramar_mi_turno",
    }
    assert all(
        case.expected_faq_id == expected_targets[case.intent]
        for case in confusion_cases
    )


@pytest.mark.parametrize(
    ("question", "faq_id"),
    [
        ("¿Puedo reprogramar mi turno?", "faq_puedo_reprogramar_mi_turno"),
        ("¿Cuáles son las formas de pago?", "faq_cuales_son_las_formas_de_pago"),
        ("¿Atienden niños?", "faq_atienden_ninos"),
    ],
)
def test_faq_ids_are_derived_generally_from_canonical_questions(
    question: str,
    faq_id: str,
) -> None:
    assert build_faq_id(question) == faq_id


def test_loader_accepts_an_unanswerable_case_without_target(tmp_path: Path) -> None:
    row = {
        **VALID_ROW,
        "case_id": "out_of_scope_001",
        "query": "¿Cuál es el pronóstico del tiempo?",
        "expected_faq_id": "",
        "intent": "out_of_scope",
        "confusion_group": "",
        "answerable": "false",
        "split": "test",
    }

    cases = load_cases(write_cases(tmp_path / "cases.csv", [row]))

    assert cases == [
        SemanticEvaluationCase(
            case_id="out_of_scope_001",
            query="¿Cuál es el pronóstico del tiempo?",
            expected_faq_id=None,
            intent="out_of_scope",
            confusion_group=None,
            answerable=False,
            split="test",
        )
    ]


def test_loader_rejects_a_missing_dataset(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError, match="Evaluation dataset not found"):
        load_cases(missing_path)


def test_loader_rejects_a_dataset_without_cases(tmp_path: Path) -> None:
    path = write_cases(tmp_path / "empty.csv", [])

    with pytest.raises(ValueError, match="contains no cases"):
        load_cases(path)


def test_loader_rejects_missing_columns(tmp_path: Path) -> None:
    fields = [field for field in EVALUATION_FIELDS if field != "split"]
    path = write_cases(tmp_path / "missing_column.csv", [VALID_ROW], fieldnames=fields)

    with pytest.raises(ValueError, match="Missing evaluation columns: split"):
        load_cases(path)


def test_loader_rejects_duplicate_columns(tmp_path: Path) -> None:
    path = tmp_path / "duplicate_columns.csv"
    path.write_text(
        ",".join([*EVALUATION_FIELDS, "split"]) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate evaluation columns: split"):
        load_cases(path)


def test_loader_rejects_unexpected_columns(tmp_path: Path) -> None:
    fields = [*EVALUATION_FIELDS, "notes"]
    path = write_cases(
        tmp_path / "unexpected_column.csv",
        [{**VALID_ROW, "notes": "not part of the current schema"}],
        fieldnames=fields,
    )

    with pytest.raises(ValueError, match="Unexpected evaluation columns: notes"):
        load_cases(path)


def test_loader_rejects_rows_with_too_many_values(tmp_path: Path) -> None:
    path = tmp_path / "too_many_values.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(EVALUATION_FIELDS)
        writer.writerow(
            [*[VALID_ROW[field] for field in EVALUATION_FIELDS], "unexpected"]
        )

    with pytest.raises(ValueError, match="Malformed evaluation row 2"):
        load_cases(path)


@pytest.mark.parametrize(
    "field",
    ["case_id", "query", "intent", "answerable", "split"],
)
def test_loader_rejects_incomplete_required_values(
    tmp_path: Path,
    field: str,
) -> None:
    row = {**VALID_ROW, field: "   "}
    path = write_cases(tmp_path / f"missing_{field}.csv", [row])

    with pytest.raises(ValueError, match=f"Missing required value '{field}'"):
        load_cases(path)


def test_loader_rejects_duplicate_case_ids(tmp_path: Path) -> None:
    duplicate = {
        **VALID_ROW,
        "case_id": VALID_ROW["case_id"].upper(),
        "query": "Otra consulta válida",
    }
    path = write_cases(tmp_path / "duplicate_ids.csv", [VALID_ROW, duplicate])

    with pytest.raises(ValueError, match="Duplicate case_id"):
        load_cases(path)


def test_loader_rejects_duplicate_normalized_queries(tmp_path: Path) -> None:
    duplicate = {
        **VALID_ROW,
        "case_id": "semantic_case_002",
        "query": "  ¿PUEDO   CAMBIAR MI TURNO?  ",
    }
    path = write_cases(tmp_path / "duplicate_queries.csv", [VALID_ROW, duplicate])

    with pytest.raises(ValueError, match="Duplicate query"):
        load_cases(path)


@pytest.mark.parametrize("answerable", ["yes", "1"])
def test_loader_rejects_invalid_answerable_values(
    tmp_path: Path,
    answerable: str,
) -> None:
    path = write_cases(
        tmp_path / "invalid_answerable.csv",
        [{**VALID_ROW, "answerable": answerable}],
    )

    with pytest.raises(ValueError, match="Invalid answerable value"):
        load_cases(path)


@pytest.mark.parametrize("split", ["validation", "train"])
def test_loader_rejects_invalid_splits(tmp_path: Path, split: str) -> None:
    path = write_cases(
        tmp_path / "invalid_split.csv",
        [{**VALID_ROW, "split": split}],
    )

    with pytest.raises(ValueError, match="Invalid split"):
        load_cases(path)


def test_loader_rejects_an_unknown_target(tmp_path: Path) -> None:
    path = write_cases(
        tmp_path / "unknown_target.csv",
        [{**VALID_ROW, "expected_faq_id": "faq_inexistente"}],
    )

    with pytest.raises(ValueError, match="Unknown expected_faq_id"):
        load_cases(path)


def test_loader_rejects_an_answerable_case_without_target(tmp_path: Path) -> None:
    path = write_cases(
        tmp_path / "missing_target.csv",
        [{**VALID_ROW, "expected_faq_id": ""}],
    )

    with pytest.raises(ValueError, match="require expected_faq_id"):
        load_cases(path)


def test_loader_rejects_an_unanswerable_case_with_target(tmp_path: Path) -> None:
    path = write_cases(
        tmp_path / "unexpected_target.csv",
        [{**VALID_ROW, "answerable": "false"}],
    )

    with pytest.raises(ValueError, match="cannot define expected_faq_id"):
        load_cases(path)


def test_loader_rejects_duplicate_explicit_faq_ids(tmp_path: Path) -> None:
    knowledge_base_path = tmp_path / "knowledge_base.csv"
    with knowledge_base_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "faq_id",
                "intent",
                "category",
                "question",
                "aliases",
                "answer",
            ],
        )
        writer.writeheader()
        writer.writerows(
            [
                {
                    "faq_id": "faq_duplicate_identity",
                    "intent": "appointment_booking",
                    "category": "appointments",
                    "question": "Canonical question one?",
                    "aliases": "[]",
                    "answer": "Canonical answer one.",
                },
                {
                    "faq_id": "faq_duplicate_identity",
                    "intent": "appointment_booking",
                    "category": "appointments",
                    "question": "Canonical question two?",
                    "aliases": "[]",
                    "answer": "Canonical answer two.",
                },
            ]
        )
    path = write_cases(
        tmp_path / "cases.csv",
        [
            {
                **VALID_ROW,
                "expected_faq_id": "faq_duplicate_identity",
            }
        ],
    )

    with pytest.raises(ValueError, match="Duplicate faq_id"):
        load_semantic_evaluation_cases(
            path,
            knowledge_base_path=knowledge_base_path,
        )


def test_evaluation_dataset_import_does_not_load_ml_integrations() -> None:
    script = """
import importlib.abc
import sys

blocked = {"chromadb", "sentence_transformers", "torch", "transformers"}

class BlockedImportFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] in blocked:
            raise AssertionError(f"unexpected integration import: {fullname}")
        return None

sys.meta_path.insert(0, BlockedImportFinder())

import src.evaluation_dataset as evaluation_dataset

assert evaluation_dataset.SemanticEvaluationCase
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
