from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import src.semantic_benchmark as semantic_benchmark
from src.evaluation_dataset import build_faq_id
from src.retrieval import RetrievalResult
from src.semantic_benchmark import (
    CASE_RESULT_COLUMNS,
    METADATA_COLUMNS,
    METRICS_COLUMNS,
    RANKING_COLUMNS,
    compute_corpus_sha256,
    run_semantic_retrieval_benchmark,
    save_semantic_benchmark,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CASE_FIELDS = [
    "case_id",
    "query",
    "expected_faq_id",
    "intent",
    "confusion_group",
    "answerable",
    "split",
]


class FakeRetriever:
    def __init__(
        self,
        rankings: dict[str, list[tuple[str, float]]],
        faq_ids_by_question: dict[str, str],
        top_k: int,
    ) -> None:
        self.rankings = rankings
        self.faq_ids_by_question = faq_ids_by_question
        self.top_k = top_k
        self.queries: list[str] = []

    def retrieve(self, question: str) -> RetrievalResult:
        self.queries.append(question)
        ranking = self.rankings[question][: self.top_k]
        return RetrievalResult(
            documents=[f"Document for {canonical}" for canonical, _ in ranking],
            metadatas=[
                {
                    "faq_id": self.faq_ids_by_question[canonical],
                    "pregunta_original": canonical,
                    "respuesta_original": f"Answer for {canonical}",
                }
                for canonical, _ in ranking
            ],
            distances=[distance for _, distance in ranking],
        )


class RecordingRetrieverFactory:
    def __init__(
        self,
        rankings: dict[str, list[tuple[str, float]]],
        faq_ids_by_question: dict[str, str],
    ) -> None:
        self.rankings = rankings
        self.faq_ids_by_question = faq_ids_by_question
        self.calls: list[dict[str, Any]] = []
        self.retriever: FakeRetriever | None = None

    def __call__(self, **kwargs: Any) -> FakeRetriever:
        self.calls.append(kwargs)
        self.retriever = FakeRetriever(
            self.rankings,
            self.faq_ids_by_question,
            kwargs["top_k"],
        )
        return self.retriever


def _ranking_with_target(
    questions: list[str],
    target: str,
    expected_rank: int,
) -> list[tuple[str, float]]:
    ordered = [question for question in questions if question != target]
    ordered.insert(expected_rank - 1, target)
    return [
        (question, round(0.1 * rank, 10))
        for rank, question in enumerate(ordered, start=1)
    ]


def _write_csv(
    path: Path,
    fieldnames: list[str],
    rows: list[dict[str, str]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def benchmark_fixture(tmp_path: Path) -> SimpleNamespace:
    questions = [f"Canonical question {index}?" for index in range(1, 13)]
    answers = [f"Canonical answer {index}." for index in range(1, 13)]
    faq_ids = [f"faq_permanent_record_{index}" for index in range(1, 13)]
    knowledge_base_path = tmp_path / "knowledge_base.csv"
    _write_csv(
        knowledge_base_path,
        ["faq_id", "intent", "category", "question", "aliases", "answer"],
        [
            {
                "faq_id": faq_id,
                "intent": "appointment_booking",
                "category": "appointments",
                "question": question,
                "aliases": "[]",
                "answer": answer,
            }
            for faq_id, question, answer in zip(faq_ids, questions, answers)
        ],
    )

    cases = [
        {
            "case_id": "dev_rank_1",
            "query": "dev query rank one",
            "expected_faq_id": faq_ids[0],
            "intent": "intent_one",
            "confusion_group": "close_intents",
            "answerable": "true",
            "split": "dev",
        },
        {
            "case_id": "dev_rank_3",
            "query": "dev query rank three",
            "expected_faq_id": faq_ids[2],
            "intent": "intent_three",
            "confusion_group": "",
            "answerable": "true",
            "split": "dev",
        },
        {
            "case_id": "dev_rank_11",
            "query": "dev query rank eleven",
            "expected_faq_id": faq_ids[10],
            "intent": "intent_eleven",
            "confusion_group": "",
            "answerable": "true",
            "split": "dev",
        },
        {
            "case_id": "dev_unanswerable",
            "query": "an out of scope dev query",
            "expected_faq_id": "",
            "intent": "out_of_scope",
            "confusion_group": "",
            "answerable": "false",
            "split": "dev",
        },
        {
            "case_id": "test_rank_5",
            "query": "test query rank five",
            "expected_faq_id": faq_ids[4],
            "intent": "intent_five",
            "confusion_group": "",
            "answerable": "true",
            "split": "test",
        },
        {
            "case_id": "test_rank_10",
            "query": "test query rank ten",
            "expected_faq_id": faq_ids[9],
            "intent": "intent_ten",
            "confusion_group": "close_intents",
            "answerable": "true",
            "split": "test",
        },
    ]
    dataset_path = tmp_path / "semantic_cases.csv"
    _write_csv(dataset_path, CASE_FIELDS, cases)

    rankings = {
        cases[0]["query"]: _ranking_with_target(questions, questions[0], 1),
        cases[1]["query"]: _ranking_with_target(questions, questions[2], 3),
        cases[2]["query"]: _ranking_with_target(questions, questions[10], 11),
        cases[3]["query"]: [
            (question, round(0.1 * rank, 10))
            for rank, question in enumerate(questions, start=1)
        ],
        cases[4]["query"]: _ranking_with_target(questions, questions[4], 5),
        cases[5]["query"]: _ranking_with_target(questions, questions[9], 10),
    }
    factory = RecordingRetrieverFactory(
        rankings,
        dict(zip(questions, faq_ids)),
    )

    return SimpleNamespace(
        answers=answers,
        cases=cases,
        dataset_path=dataset_path,
        factory=factory,
        faq_ids=faq_ids,
        knowledge_base_path=knowledge_base_path,
        questions=questions,
    )


def _run(fixture: SimpleNamespace, **overrides: object):
    arguments: dict[str, object] = {
        "dataset_path": fixture.dataset_path,
        "knowledge_base_path": fixture.knowledge_base_path,
        "embedding_model": "example/e5-test-model",
        "max_top_k": 20,
        "split": "all",
        "retriever_factory": fixture.factory,
    }
    arguments.update(overrides)
    return run_semantic_retrieval_benchmark(**arguments)


def test_runner_builds_rankings_metrics_margins_and_metadata(
    benchmark_fixture: SimpleNamespace,
) -> None:
    run = _run(benchmark_fixture)

    assert len(benchmark_fixture.factory.calls) == 1
    factory_call = benchmark_fixture.factory.calls[0]
    assert factory_call["embedding_model_name"] == "example/e5-test-model"
    assert factory_call["collection_name"] == "semantic_retrieval_benchmark"
    assert factory_call["top_k"] == 12
    assert factory_call["ids"] == [f"doc_{index}" for index in range(12)]
    assert len(factory_call["documents"]) == 12
    assert run.metadata.model == "example/e5-test-model"
    assert run.metadata.requested_top_k == 20
    assert run.metadata.effective_top_k == 12
    assert run.metadata.document_count == 12
    assert run.metadata.dataset_schema_version == "1.0"
    assert run.metadata.selected_split == "all"
    assert len(run.metadata.corpus_sha256) == 64

    assert benchmark_fixture.factory.retriever is not None
    assert benchmark_fixture.factory.retriever.queries == [
        case["query"] for case in benchmark_fixture.cases
    ]

    results = {result.case_id: result for result in run.case_results}
    assert results["dev_rank_1"].expected_rank == 1
    assert results["dev_rank_1"].hit_at_1 is True
    assert results["dev_rank_1"].reciprocal_rank == 1.0
    assert results["dev_rank_1"].top1_distance == pytest.approx(0.1)
    assert results["dev_rank_1"].top1_similarity == pytest.approx(0.9)
    assert results["dev_rank_1"].top1_top2_margin == pytest.approx(0.1)
    assert results["dev_rank_3"].expected_rank == 3
    assert results["dev_rank_3"].hit_at_1 is False
    assert results["dev_rank_3"].hit_at_3 is True
    assert results["dev_rank_3"].reciprocal_rank == pytest.approx(1 / 3)
    assert results["dev_rank_11"].expected_rank == 11
    assert results["dev_rank_11"].hit_at_10 is False
    assert results["dev_rank_11"].reciprocal_rank == pytest.approx(1 / 11)

    unanswerable = results["dev_unanswerable"]
    assert unanswerable.expected_rank is None
    assert unanswerable.hit_at_1 is None
    assert unanswerable.hit_at_10 is None
    assert unanswerable.reciprocal_rank is None
    unanswerable_ranking = [
        row for row in run.rankings if row.case_id == "dev_unanswerable"
    ]
    assert all(row.is_expected_target is None for row in unanswerable_ranking)

    target_at_11 = next(
        row
        for row in run.rankings
        if row.case_id == "dev_rank_11" and row.rank == 11
    )
    assert target_at_11.retrieved_faq_id == benchmark_fixture.faq_ids[10]
    assert target_at_11.retrieved_question == benchmark_fixture.questions[10]
    assert target_at_11.distance == pytest.approx(1.1)
    assert target_at_11.similarity == pytest.approx(-0.1)
    assert target_at_11.is_expected_target is True

    metrics = {row.split: row for row in run.metrics}
    dev = metrics["dev"]
    assert dev.answerable_cases == 3
    assert dev.recall_at_1 == pytest.approx(1 / 3)
    assert dev.recall_at_3 == pytest.approx(2 / 3)
    assert dev.recall_at_5 == pytest.approx(2 / 3)
    assert dev.recall_at_10 == pytest.approx(2 / 3)
    assert dev.mrr_at_10 == pytest.approx(4 / 9)
    assert dev.misses == 1

    test = metrics["test"]
    assert test.answerable_cases == 2
    assert test.recall_at_1 == 0.0
    assert test.recall_at_3 == 0.0
    assert test.recall_at_5 == pytest.approx(1 / 2)
    assert test.recall_at_10 == 1.0
    assert test.mrr_at_10 == pytest.approx(0.15)
    assert test.misses == 0


def test_runner_filters_splits_without_reordering_cases(
    benchmark_fixture: SimpleNamespace,
) -> None:
    run = _run(benchmark_fixture, split="test")

    assert run.metadata.selected_split == "test"
    assert [result.case_id for result in run.case_results] == [
        "test_rank_5",
        "test_rank_10",
    ]
    assert [metric.split for metric in run.metrics] == ["test"]
    assert benchmark_fixture.factory.retriever is not None
    assert benchmark_fixture.factory.retriever.queries == [
        "test query rank five",
        "test query rank ten",
    ]


def test_runner_uses_the_full_small_corpus_and_has_no_singleton_margin(
    benchmark_fixture: SimpleNamespace,
) -> None:
    question = "Only canonical question?"
    _write_csv(
        benchmark_fixture.knowledge_base_path,
        ["faq_id", "intent", "category", "question", "aliases", "answer"],
        [
            {
                "faq_id": "faq_only_permanent_record",
                "intent": "appointment_booking",
                "category": "appointments",
                "question": question,
                "aliases": "[]",
                "answer": "Only canonical answer.",
            }
        ],
    )
    case = {
        "case_id": "only_case",
        "query": "only semantic query",
        "expected_faq_id": "faq_only_permanent_record",
        "intent": "only_intent",
        "confusion_group": "",
        "answerable": "true",
        "split": "dev",
    }
    _write_csv(benchmark_fixture.dataset_path, CASE_FIELDS, [case])
    benchmark_fixture.factory = RecordingRetrieverFactory(
        {case["query"]: [(question, 0.25)]},
        {question: "faq_only_permanent_record"},
    )

    run = _run(benchmark_fixture, max_top_k=10)

    assert run.metadata.requested_top_k == 10
    assert run.metadata.effective_top_k == 1
    assert benchmark_fixture.factory.calls[0]["top_k"] == 1
    assert len(run.rankings) == 1
    result = run.case_results[0]
    assert result.hit_at_1 is True
    assert result.hit_at_3 is True
    assert result.hit_at_5 is True
    assert result.hit_at_10 is True
    assert result.top1_similarity == pytest.approx(0.75)
    assert result.top1_top2_margin is None


def test_runner_uses_explicit_metadata_faq_id_instead_of_question_slug(
    benchmark_fixture: SimpleNamespace,
) -> None:
    run = _run(benchmark_fixture, split="dev")

    first_ranking = next(
        row
        for row in run.rankings
        if row.case_id == "dev_rank_1" and row.rank == 1
    )

    assert first_ranking.retrieved_question == benchmark_fixture.questions[0]
    assert first_ranking.retrieved_faq_id == benchmark_fixture.faq_ids[0]
    assert first_ranking.retrieved_faq_id != build_faq_id(
        first_ranking.retrieved_question
    )
    assert first_ranking.is_expected_target is True


def test_corpus_hash_is_stable_and_sensitive_to_order_and_content(
    benchmark_fixture: SimpleNamespace,
) -> None:
    digest = compute_corpus_sha256(
        benchmark_fixture.faq_ids,
        benchmark_fixture.questions,
        benchmark_fixture.answers,
    )

    assert digest == (
        "9a02118f7065063ad839450abde8028250ae359d0a2c349ea3992a1acf811249"
    )
    assert digest == compute_corpus_sha256(
        list(benchmark_fixture.faq_ids),
        list(benchmark_fixture.questions),
        list(benchmark_fixture.answers),
    )
    assert digest != compute_corpus_sha256(
        list(reversed(benchmark_fixture.faq_ids)),
        list(reversed(benchmark_fixture.questions)),
        list(reversed(benchmark_fixture.answers)),
    )
    changed_answers = [*benchmark_fixture.answers]
    changed_answers[-1] = "Changed answer."
    assert digest != compute_corpus_sha256(
        benchmark_fixture.faq_ids,
        benchmark_fixture.questions,
        changed_answers,
    )
    changed_faq_ids = [*benchmark_fixture.faq_ids]
    changed_faq_ids[-1] = "faq_reassigned_identity"
    assert digest != compute_corpus_sha256(
        changed_faq_ids,
        benchmark_fixture.questions,
        benchmark_fixture.answers,
    )


@pytest.mark.parametrize(
    ("faq_ids", "questions", "answers", "message"),
    [
        ([], [], [], "at least one document"),
        (["faq_question"], ["Question"], [], "same length"),
    ],
)
def test_corpus_hash_rejects_invalid_inputs(
    faq_ids: list[str],
    questions: list[str],
    answers: list[str],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        compute_corpus_sha256(faq_ids, questions, answers)


def test_json_output_has_fixed_structured_schemas(
    benchmark_fixture: SimpleNamespace,
    tmp_path: Path,
) -> None:
    run = _run(benchmark_fixture, split="test")
    output_path = tmp_path / "artifacts" / "benchmark.json"

    written = save_semantic_benchmark(run, output_path)
    payload = json.loads(output_path.read_text(encoding="utf-8"))

    assert written == [output_path]
    assert list(payload) == [
        "case_results",
        "metadata",
        "metrics",
        "rankings",
    ]
    assert set(payload["metadata"]) == set(METADATA_COLUMNS)
    assert set(payload["metrics"][0]) == set(METRICS_COLUMNS)
    assert set(payload["case_results"][0]) == set(CASE_RESULT_COLUMNS)
    assert set(payload["rankings"][0]) == set(RANKING_COLUMNS)


def test_csv_output_writes_four_tables_with_fixed_columns(
    benchmark_fixture: SimpleNamespace,
    tmp_path: Path,
) -> None:
    run = _run(benchmark_fixture, split="dev")
    output_path = tmp_path / "benchmark.csv"

    written = save_semantic_benchmark(run, output_path)

    assert [path.name for path in written] == [
        "benchmark_metadata.csv",
        "benchmark_metrics.csv",
        "benchmark_case_results.csv",
        "benchmark_rankings.csv",
    ]
    expected_columns = [
        METADATA_COLUMNS,
        METRICS_COLUMNS,
        CASE_RESULT_COLUMNS,
        RANKING_COLUMNS,
    ]
    for path, columns in zip(written, expected_columns):
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            assert reader.fieldnames == list(columns)
            assert list(reader)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"embedding_model": "  "}, "embedding_model cannot be empty"),
        ({"max_top_k": 10.5}, "must be an integer"),
        ({"max_top_k": True}, "must be an integer"),
        ({"max_top_k": 9}, "greater than or equal to 10"),
        ({"split": "train"}, "dev, test, all"),
    ],
)
def test_runner_rejects_invalid_configuration_before_creating_retriever(
    benchmark_fixture: SimpleNamespace,
    overrides: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        _run(benchmark_fixture, **overrides)

    assert benchmark_fixture.factory.calls == []


@pytest.mark.parametrize("failure", ["misaligned", "incomplete", "non_finite"])
def test_runner_rejects_malformed_retrieval_results(
    benchmark_fixture: SimpleNamespace,
    failure: str,
) -> None:
    class MalformedRetriever:
        def retrieve(self, question: str) -> RetrievalResult:
            if failure == "misaligned":
                return RetrievalResult(
                    documents=["document"],
                    metadatas=[],
                    distances=[0.1],
                )
            if failure == "incomplete":
                return RetrievalResult(
                    documents=[],
                    metadatas=[],
                    distances=[],
                )
            return RetrievalResult(
                documents=["document"],
                metadatas=[
                    {
                        "faq_id": "faq_permanent_record_1",
                        "pregunta_original": "Canonical question 1?",
                    }
                ],
                distances=[float("nan")],
            )

    with pytest.raises(ValueError, match="misaligned|incomplete|non-finite"):
        _run(
            benchmark_fixture,
            split="test",
            retriever_factory=lambda **kwargs: MalformedRetriever(),
        )


def test_output_rejects_unknown_format_without_creating_parent(
    benchmark_fixture: SimpleNamespace,
    tmp_path: Path,
) -> None:
    run = _run(benchmark_fixture, split="test")
    output_path = tmp_path / "missing" / "benchmark.txt"

    with pytest.raises(ValueError, match="must end in .json or .csv"):
        save_semantic_benchmark(run, output_path)

    assert not output_path.parent.exists()


def test_benchmark_command_routes_selected_options_without_real_models(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    captured: dict[str, object] = {}
    output_path = tmp_path / "selected-output.json"
    fake_run = SimpleNamespace(
        metadata=SimpleNamespace(
            model="selected/model",
            selected_split="dev",
            effective_top_k=12,
            requested_top_k=12,
        )
    )

    def fake_runner(**kwargs: object) -> SimpleNamespace:
        captured["runner"] = kwargs
        return fake_run

    def fake_save(run: object, path: Path) -> list[Path]:
        captured["save"] = (run, path)
        return [path]

    monkeypatch.setattr(
        semantic_benchmark,
        "run_semantic_retrieval_benchmark",
        fake_runner,
    )
    monkeypatch.setattr(
        semantic_benchmark,
        "save_semantic_benchmark",
        fake_save,
    )

    exit_code = semantic_benchmark.main(
        [
            "--model",
            "selected/model",
            "--max-top-k",
            "12",
            "--split",
            "dev",
            "--dataset",
            "selected-cases.csv",
            "--knowledge-base",
            "selected-knowledge.csv",
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 0
    assert captured["runner"] == {
        "dataset_path": Path("selected-cases.csv"),
        "knowledge_base_path": Path("selected-knowledge.csv"),
        "embedding_model": "selected/model",
        "max_top_k": 12,
        "split": "dev",
    }
    assert captured["save"] == (fake_run, output_path)
    assert "model=selected/model, split=dev, top_k=12/12" in capsys.readouterr().out


def test_benchmark_command_help_does_not_load_ml_integrations() -> None:
    script = """
import importlib.abc
import runpy
import sys

blocked = {"chromadb", "sentence_transformers", "torch", "transformers"}

class BlockedImportFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] in blocked:
            raise AssertionError(f"unexpected integration import: {fullname}")
        return None

sys.meta_path.insert(0, BlockedImportFinder())
sys.argv = ["semantic_benchmark", "--help"]
runpy.run_module("src.semantic_benchmark", run_name="__main__")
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
    assert "--max-top-k" in completed.stdout
    assert "--split {dev,test,all}" in completed.stdout
    assert "--output OUTPUT" in completed.stdout
