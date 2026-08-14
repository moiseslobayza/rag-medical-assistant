from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import call

import pytest

from src import MedicalRAGChatbot, RetrievalResult


SCHEMA_FIELDS = [
    "faq_id",
    "intent",
    "category",
    "question",
    "aliases",
    "answer",
]
CSV_ROWS = [
    {
        "faq_id": "faq_como_puedo_sacar_un_turno",
        "intent": "appointment_booking",
        "category": "appointments",
        "question": "¿Cómo puedo sacar un turno?",
        "aliases": "[]",
        "answer": "Podés solicitarlo por WhatsApp.",
    },
    {
        "faq_id": "faq_como_confirmo_mi_turno",
        "intent": "appointment_confirmation",
        "category": "appointments",
        "question": "¿Cómo confirmo mi turno?",
        "aliases": "[]",
        "answer": "Respondé el mensaje de confirmación.",
    },
]
VALIDATED_ROWS = [
    {**row, "aliases": ()}
    for row in CSV_ROWS
]


def write_knowledge_base(path: Path, rows: list[dict[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCHEMA_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def build_chatbot(
    tmp_path: Path,
    *,
    rows: list[dict[str, str]] | None = None,
    top_k: int = 3,
) -> MedicalRAGChatbot:
    path = write_knowledge_base(
        tmp_path / "knowledge_base.csv",
        CSV_ROWS if rows is None else rows,
    )
    return MedicalRAGChatbot.from_csv(path, top_k=top_k)


def test_from_csv_loads_valid_knowledge_base(
    tmp_path: Path,
    pipeline_doubles: object,
) -> None:
    chatbot = build_chatbot(tmp_path)

    assert chatbot.knowledge_base.to_dict("records") == VALIDATED_ROWS
    assert chatbot.documents is chatbot.retriever.documents
    assert chatbot.ids is chatbot.retriever.ids
    assert chatbot.metadatas is chatbot.retriever.metadatas
    assert chatbot.embedding_model is chatbot.retriever.embedding_model
    assert chatbot.client is chatbot.retriever.client
    assert chatbot.collection is chatbot.retriever.collection
    assert chatbot.device == chatbot.generator.device
    assert chatbot.tokenizer is chatbot.generator.tokenizer
    assert chatbot.llm is chatbot.generator.llm


def test_from_csv_rejects_missing_file_before_loading_models(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError) as error:
        MedicalRAGChatbot.from_csv(missing_path)

    assert str(error.value) == f"Knowledge base not found: {missing_path}"


def test_from_csv_rejects_missing_required_columns(tmp_path: Path) -> None:
    path = tmp_path / "missing_column.csv"
    path.write_text(
        "faq_id,intent,category,question,aliases\n"
        'faq_turno,appointment_booking,appointments,"¿Cómo solicito un turno?",[]\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Missing required columns: answer"):
        MedicalRAGChatbot.from_csv(path)


@pytest.mark.parametrize(
    "csv_contents",
    [
        "faq_id,intent,category,question,aliases,answer\n",
        (
            "faq_id,intent,category,question,aliases,answer\n"
            'faq_one,appointment_booking,appointments,,[],"Respuesta sin pregunta"\n'
            'faq_two,appointment_booking,appointments,"Pregunta sin respuesta",[],\n'
        ),
        (
            "faq_id,intent,category,question,aliases,answer\n"
            'faq_blank,appointment_booking,appointments,"   ",[],"  "\n'
        ),
    ],
    ids=["no-rows", "missing-values", "whitespace-only"],
)
def test_from_csv_rejects_knowledge_base_without_valid_rows(
    tmp_path: Path,
    csv_contents: str,
) -> None:
    path = tmp_path / "invalid_rows.csv"
    path.write_text(csv_contents, encoding="utf-8")

    with pytest.raises(
        ValueError,
        match="The knowledge base contains no valid records",
    ):
        MedicalRAGChatbot.from_csv(path)


def test_documents_and_e5_passage_prefix_are_indexed(
    tmp_path: Path,
    pipeline_doubles: object,
) -> None:
    build_chatbot(tmp_path)

    expected_documents = [
        "Pregunta frecuente: ¿Cómo puedo sacar un turno?\n"
        "Respuesta: Podés solicitarlo por WhatsApp.",
        "Pregunta frecuente: ¿Cómo confirmo mi turno?\n"
        "Respuesta: Respondé el mensaje de confirmación.",
    ]
    assert pipeline_doubles.indexed["documents"] == expected_documents
    assert pipeline_doubles.indexed["ids"] == ["doc_0", "doc_1"]
    first_embedding_call = pipeline_doubles.embedding.encode.call_args_list[0]
    assert first_embedding_call.args[0] == [
        f"passage: {document}" for document in expected_documents
    ]
    assert first_embedding_call.kwargs == {
        "convert_to_numpy": True,
        "normalize_embeddings": True,
    }
    pipeline_doubles.chroma_client.create_collection.assert_called_once_with(
        name="medical_office_knowledge",
        metadata={"hnsw:space": "cosine"},
    )


def test_e5_query_prefix_is_sent_to_embedder(
    tmp_path: Path,
    pipeline_doubles: object,
) -> None:
    chatbot = build_chatbot(tmp_path, top_k=1)

    retrieval = chatbot.retrieve_context("  ¿Cómo reservo?  ")

    last_embedding_call = pipeline_doubles.embedding.encode.call_args_list[-1]
    assert last_embedding_call.args[0] == ["query: ¿Cómo reservo?"]
    assert last_embedding_call.kwargs == {
        "convert_to_numpy": True,
        "normalize_embeddings": True,
    }
    assert retrieval == RetrievalResult(
        documents=[pipeline_doubles.indexed["documents"][0]],
        metadatas=[pipeline_doubles.indexed["metadatas"][0]],
        distances=[0.1],
    )


def test_facade_uses_reassigned_top_k_for_retrieval(
    tmp_path: Path,
    pipeline_doubles: object,
) -> None:
    chatbot = build_chatbot(tmp_path, top_k=5)
    chatbot.top_k = 1

    chatbot.retrieve_context("Consulta")

    assert pipeline_doubles.collection.query.call_args.kwargs["n_results"] == 1


def test_facade_forwards_reassigned_generation_attributes(
    tmp_path: Path,
    pipeline_doubles: object,
) -> None:
    chatbot = build_chatbot(tmp_path)
    replacement_tokenizer = object()
    replacement_llm = object()

    chatbot.device = "cuda"
    chatbot.tokenizer = replacement_tokenizer
    chatbot.llm = replacement_llm

    assert chatbot.generator.device == "cuda"
    assert chatbot.generator.tokenizer is replacement_tokenizer
    assert chatbot.generator.llm is replacement_llm


@pytest.mark.parametrize("top_k", [0, -1])
def test_rejects_non_positive_top_k(
    tmp_path: Path,
    top_k: int,
) -> None:
    path = write_knowledge_base(tmp_path / "knowledge_base.csv", CSV_ROWS)

    with pytest.raises(
        ValueError,
        match="top_k must be greater than or equal to 1",
    ):
        MedicalRAGChatbot.from_csv(path, top_k=top_k)


def test_answer_rejects_blank_question(
    tmp_path: Path,
    pipeline_doubles: object,
) -> None:
    chatbot = build_chatbot(tmp_path)

    with pytest.raises(ValueError, match="The question cannot be empty"):
        chatbot.answer("   ")

    pipeline_doubles.collection.query.assert_not_called()
    pipeline_doubles.language_model.generate.assert_not_called()


def test_pipeline_uses_retrieval_context_and_generation_doubles(
    tmp_path: Path,
    pipeline_doubles: object,
) -> None:
    chatbot = build_chatbot(tmp_path, top_k=5)

    question = "¿Cómo confirmo mi turno?"
    answer = chatbot.answer(question)

    assert answer == "Respuesta generada de prueba."
    assert pipeline_doubles.collection.query.call_args.kwargs["n_results"] == 2
    context = "\n\n".join(pipeline_doubles.indexed["documents"])
    expected_prompt = f"""
Use the context to answer the question.
Answer only in Spanish.
Do not invent information.
If the context does not contain enough information, say that the consultorio should be contacted directly.

Context:
{context}

Question:
{question}

Answer in Spanish:
""".strip()
    assert pipeline_doubles.tokenizer.call_args == call(
        expected_prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )

    generate_kwargs = pipeline_doubles.language_model.generate.call_args.kwargs
    assert set(generate_kwargs) == {
        "input_ids",
        "attention_mask",
        "max_new_tokens",
        "do_sample",
        "num_beams",
    }
    assert generate_kwargs["max_new_tokens"] == 100
    assert generate_kwargs["do_sample"] is False
    assert generate_kwargs["num_beams"] == 4
    pipeline_doubles.tokenizer.decode.assert_called_once_with(
        [101, 102],
        skip_special_tokens=True,
    )
    pipeline_doubles.torch.inference_mode.assert_called_once_with()
