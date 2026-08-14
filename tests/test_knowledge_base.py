from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from src.knowledge_base import (
    build_documents,
    build_ids,
    build_metadatas,
    load_knowledge_base,
    validate_knowledge_base,
)
from src.retrieval import prepare_documents
from src.semantic_benchmark import compute_corpus_sha256


SCHEMA_FIELDS = [
    "faq_id",
    "intent",
    "category",
    "question",
    "aliases",
    "answer",
]
PRODUCTION_KNOWLEDGE_BASE = (
    Path(__file__).resolve().parents[1] / "data" / "knowledge_base.csv"
)
EXPECTED_FAQ_IDS = [
    "faq_como_puedo_sacar_un_turno",
    "faq_cuales_son_los_horarios_de_atencion",
    "faq_donde_queda_el_consultorio",
    "faq_atienden_por_obra_social",
    "faq_puedo_atenderme_de_forma_particular",
    "faq_como_hago_para_cancelar_un_turno",
    "faq_puedo_reprogramar_mi_turno",
    "faq_que_datos_necesito_para_pedir_un_turno",
    "faq_atienden_urgencias",
    "faq_puedo_pedir_una_receta_por_whatsapp",
    "faq_hacen_certificados_medicos",
    "faq_cuanto_dura_una_consulta",
    "faq_que_pasa_si_llego_tarde_al_turno",
    "faq_debo_llevar_estudios_anteriores",
    "faq_puedo_ir_acompanado_a_la_consulta",
    "faq_atienden_ninos",
    "faq_cuales_son_las_formas_de_pago",
    "faq_entregan_factura",
    "faq_puedo_consultar_resultados_de_estudios_por_whatsapp",
    "faq_como_confirmo_mi_turno",
]


def faq_row(
    faq_id: str,
    question: str,
    answer: str,
    *,
    intent: str = "appointment_booking",
    category: str = "appointments",
    aliases: str = "[]",
) -> dict[str, str]:
    return {
        "faq_id": faq_id,
        "intent": intent,
        "category": category,
        "question": question,
        "aliases": aliases,
        "answer": answer,
    }


def write_rows(path: Path, rows: list[dict[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCHEMA_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _sequence_sha256(values: list[str]) -> str:
    payload = json.dumps(
        values,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def test_knowledge_base_preserves_cleaning_order_and_artifacts(tmp_path: Path) -> None:
    path = write_rows(
        tmp_path / "knowledge_base.csv",
        [
            faq_row(
                "faq_first",
                "  Primera pregunta  ",
                " Primera respuesta ",
            ),
            faq_row("faq_invalid_question", "", "Fila inválida"),
            faq_row("faq_second", "Segunda pregunta", "  Segunda respuesta"),
            faq_row("faq_invalid_answer", "Fila inválida", "   "),
        ],
    )

    validated = validate_knowledge_base(load_knowledge_base(path))
    documents = build_documents(validated)

    assert validated.to_dict("records") == [
        {
            "faq_id": "faq_first",
            "intent": "appointment_booking",
            "category": "appointments",
            "question": "Primera pregunta",
            "aliases": (),
            "answer": "Primera respuesta",
        },
        {
            "faq_id": "faq_second",
            "intent": "appointment_booking",
            "category": "appointments",
            "question": "Segunda pregunta",
            "aliases": (),
            "answer": "Segunda respuesta",
        },
    ]
    assert documents == [
        "Pregunta frecuente: Primera pregunta\nRespuesta: Primera respuesta",
        "Pregunta frecuente: Segunda pregunta\nRespuesta: Segunda respuesta",
    ]
    assert build_ids(documents) == ["doc_0", "doc_1"]
    assert build_metadatas(validated) == [
        {
            "faq_id": "faq_first",
            "intent": "appointment_booking",
            "category": "appointments",
            "pregunta_original": "Primera pregunta",
            "respuesta_original": "Primera respuesta",
        },
        {
            "faq_id": "faq_second",
            "intent": "appointment_booking",
            "category": "appointments",
            "pregunta_original": "Segunda pregunta",
            "respuesta_original": "Segunda respuesta",
        },
    ]


def test_production_knowledge_base_has_permanent_identity_and_stable_artifacts() -> None:
    knowledge_base = validate_knowledge_base(
        load_knowledge_base(PRODUCTION_KNOWLEDGE_BASE)
    )
    documents = build_documents(knowledge_base)
    passages = prepare_documents(documents, "intfloat/multilingual-e5-small")
    metadatas = build_metadatas(knowledge_base)

    assert len(knowledge_base) == 20
    assert knowledge_base["faq_id"].tolist() == EXPECTED_FAQ_IDS
    assert knowledge_base["aliases"].tolist() == [()] * 20
    assert len(set(knowledge_base["question"])) == 20
    assert build_ids(documents) == [f"doc_{index}" for index in range(20)]
    assert [metadata["faq_id"] for metadata in metadatas] == EXPECTED_FAQ_IDS
    assert [metadata["pregunta_original"] for metadata in metadatas] == (
        knowledge_base["question"].tolist()
    )
    assert [metadata["respuesta_original"] for metadata in metadatas] == (
        knowledge_base["answer"].tolist()
    )
    assert compute_corpus_sha256(
        knowledge_base["faq_id"].tolist(),
        knowledge_base["question"].tolist(),
        knowledge_base["answer"].tolist(),
    ) == "b3009176f1fea729704e38722d47cdb6d861adcec0e07f80180f151c4adbc17c"
    assert _sequence_sha256(documents) == (
        "c53e213a7bdc6a8c24245ce6d9e31a4f999400d953f2fde4cec4c1643607678d"
    )
    assert _sequence_sha256(passages) == (
        "dc8c9396a06da7bf10c3ff3ed330a3a4d5945112e12a2d21d99736ae5a84ea17"
    )


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("faq_id", "turnos", "Invalid faq_id: turnos"),
        ("intent", "unknown_intent", "Invalid intent: unknown_intent"),
        ("category", "unknown_category", "Invalid category: unknown_category"),
        ("aliases", "not-json", "Invalid aliases JSON"),
        ("aliases", '["Primera pregunta"]', "Alias duplicates a canonical question"),
        ("aliases", '["un alias", "Un alias"]', "Duplicate alias"),
    ],
)
def test_rejects_invalid_explicit_schema_values(
    tmp_path: Path,
    field: str,
    value: str,
    error: str,
) -> None:
    row = faq_row("faq_first", "Primera pregunta", "Primera respuesta")
    row[field] = value
    path = write_rows(tmp_path / "knowledge_base.csv", [row])

    with pytest.raises(ValueError, match=error):
        validate_knowledge_base(load_knowledge_base(path))


def test_rejects_duplicate_explicit_faq_ids(tmp_path: Path) -> None:
    path = write_rows(
        tmp_path / "knowledge_base.csv",
        [
            faq_row("faq_same", "Primera pregunta", "Primera respuesta"),
            faq_row("faq_same", "Segunda pregunta", "Segunda respuesta"),
        ],
    )

    with pytest.raises(ValueError, match="Duplicate faq_id: faq_same"):
        validate_knowledge_base(load_knowledge_base(path))


def test_load_knowledge_base_rejects_missing_file(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError) as error:
        load_knowledge_base(missing_path)

    assert str(error.value) == f"Knowledge base not found: {missing_path}"
