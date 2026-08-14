from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from experiments.semantic_reranking.contracts import (
    BaselineRankingEntry,
    CaseComparison,
    ComparisonCounts,
    ConfusionGroupMetrics,
    DependencyVersions,
    MacroMetricSet,
    MacroMetrics,
    MetricSet,
    RankingComparisonMetrics,
    RerankedRankingEntry,
    RerankingMetadata,
    RerankerConfiguration,
    RerankerMeasurements,
    RerankerReport,
)
from experiments.semantic_reranking.runner import (
    BASELINE_COMMIT,
    EXPECTED_BASELINE_METRICS,
    EXPECTED_CORPUS_SHA256,
    SemanticRerankingRun,
    run_semantic_reranking_experiment,
    save_semantic_reranking_run,
)
from experiments.semantic_reranking.huggingface import (
    MINILM_MODEL_NAME,
    MINILM_MODEL_REVISION,
)
from scripts.run_semantic_reranking import main
from src.evaluation_dataset import build_faq_id
from src.knowledge_base import (
    load_knowledge_base,
    validate_knowledge_base,
)
from src.retrieval import RetrievalResult
from src.semantic_benchmark import compute_corpus_sha256


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "run_semantic_reranking.py"
APPOINTMENT_GROUP = "appointment_cancellation_rescheduling"
CASE_COLUMNS = [
    "case_id",
    "query",
    "expected_faq_id",
    "intent",
    "confusion_group",
    "answerable",
    "split",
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


def _ranking_with_target(
    questions: list[str],
    target: str,
    expected_rank: int,
) -> list[tuple[str, float]]:
    ordered = [question for question in questions if question != target]
    ordered.insert(expected_rank - 1, target)
    return [
        (question, rank / 100)
        for rank, question in enumerate(ordered, start=1)
    ]


class FakeRetriever:
    def __init__(
        self,
        *,
        rankings: dict[str, list[tuple[str, float]]],
        documents_by_question: dict[str, str],
        top_k: int,
    ) -> None:
        self.rankings = rankings
        self.documents_by_question = documents_by_question
        self.top_k = top_k
        self.queries: list[str] = []

    def retrieve(self, question: str) -> RetrievalResult:
        self.queries.append(question)
        ranking = self.rankings[question][: self.top_k]
        return RetrievalResult(
            documents=[
                self.documents_by_question[canonical]
                for canonical, _ in ranking
            ],
            metadatas=[
                {
                    "faq_id": build_faq_id(canonical),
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
    ) -> None:
        self.rankings = rankings
        self.calls: list[dict[str, Any]] = []
        self.retriever: FakeRetriever | None = None

    def __call__(self, **kwargs: Any) -> FakeRetriever:
        self.calls.append(kwargs)
        documents_by_question = {
            metadata["pregunta_original"]: document
            for metadata, document in zip(
                kwargs["metadatas"],
                kwargs["documents"],
            )
        }
        self.retriever = FakeRetriever(
            rankings=self.rankings,
            documents_by_question=documents_by_question,
            top_k=kwargs["top_k"],
        )
        return self.retriever


class RecordingScorer:
    def __init__(self, score_function=None) -> None:
        self.score_function = score_function
        self.calls: list[list[tuple[str, str]]] = []

    def score(self, pairs):
        recorded = list(pairs)
        self.calls.append(recorded)
        if self.score_function is None:
            return [0.0] * len(recorded)
        return self.score_function(recorded)


@pytest.fixture
def experiment_fixture(tmp_path: Path) -> SimpleNamespace:
    questions = [f"Canonical question {index}?" for index in range(1, 13)]
    answers = [f"Canonical answer {index}." for index in range(1, 13)]
    faq_ids = [build_faq_id(question) for question in questions]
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

    case_specs = [
        ("rescheduling_002", 0, 4, "appointment_rescheduling", APPOINTMENT_GROUP),
        ("rescheduling_003", 0, 1, "appointment_rescheduling", APPOINTMENT_GROUP),
        ("rescheduling_004", 0, 2, "appointment_rescheduling", APPOINTMENT_GROUP),
        ("cancellation_002", 1, 5, "appointment_cancellation", APPOINTMENT_GROUP),
        ("cancellation_003", 1, 1, "appointment_cancellation", APPOINTMENT_GROUP),
        ("cancellation_004", 1, 3, "appointment_cancellation", APPOINTMENT_GROUP),
        ("other_001", 2, 1, "other_intent_1", ""),
        ("other_002", 3, 1, "other_intent_2", ""),
        ("other_003", 4, 1, "other_intent_3", ""),
        ("other_004", 5, 1, "other_intent_4", ""),
        ("other_005", 6, 2, "other_intent_5", ""),
    ]
    cases: list[dict[str, str]] = []
    rankings: dict[str, list[tuple[str, float]]] = {}
    for case_id, question_index, expected_rank, intent, group in case_specs:
        query = f"Development query for {case_id}"
        target = questions[question_index]
        cases.append(
            {
                "case_id": case_id,
                "query": query,
                "expected_faq_id": build_faq_id(target),
                "intent": intent,
                "confusion_group": group,
                "answerable": "true",
                "split": "dev",
            }
        )
        rankings[query] = _ranking_with_target(
            questions,
            target,
            expected_rank,
        )

    dataset_path = tmp_path / "semantic_cases.csv"
    _write_csv(dataset_path, CASE_COLUMNS, cases)
    factory = RecordingRetrieverFactory(rankings)
    corpus_hash = compute_corpus_sha256(faq_ids, questions, answers)
    return SimpleNamespace(
        answers=answers,
        cases=cases,
        corpus_hash=corpus_hash,
        dataset_path=dataset_path,
        factory=factory,
        knowledge_base_path=knowledge_base_path,
        questions=questions,
    )


def _run(
    fixture: SimpleNamespace,
    *,
    scorer: RecordingScorer | None = None,
    **overrides: object,
) -> SemanticRerankingRun:
    arguments: dict[str, object] = {
        "dataset_path": fixture.dataset_path,
        "knowledge_base_path": fixture.knowledge_base_path,
        "embedding_model": "example/e5-offline",
        "scorer_name": "fake/offline-scorer",
        "scorer": scorer or RecordingScorer(),
        "expected_corpus_sha256": fixture.corpus_hash,
        "retriever_factory": fixture.factory,
    }
    arguments.update(overrides)
    return run_semantic_reranking_experiment(**arguments)


def test_harness_reproduces_versioned_baseline_and_group_metrics(
    experiment_fixture: SimpleNamespace,
) -> None:
    scorer = RecordingScorer()

    run = _run(experiment_fixture, scorer=scorer)

    baseline = run.metrics.baseline
    assert baseline.recall_at_1 == pytest.approx(6 / 11)
    assert baseline.recall_at_3 == pytest.approx(9 / 11)
    assert baseline.recall_at_5 == 1.0
    assert baseline.recall_at_10 == 1.0
    assert baseline.mrr_at_10 == pytest.approx(467 / 660)
    assert baseline.answerable_cases == 11
    assert baseline.misses_at_10 == 0
    assert f"{baseline.recall_at_1:.6f}" == "0.545455"
    assert f"{baseline.recall_at_3:.6f}" == "0.818182"
    assert f"{baseline.mrr_at_10:.6f}" == "0.707576"

    assert run.metrics.reranked == baseline
    assert run.metrics.comparison == ComparisonCounts(
        improved=0,
        regressed=0,
        unchanged=11,
    )
    group = run.confusion_groups[0]
    assert group.confusion_group == APPOINTMENT_GROUP
    assert group.case_count == 6
    assert group.baseline.recall_at_1 == pytest.approx(2 / 6)
    assert group.reranked.recall_at_1 == pytest.approx(2 / 6)

    assert run.macro_metrics.target_count == 7
    assert run.macro_metrics.baseline.recall_at_1 == pytest.approx(2 / 3)
    assert run.macro_metrics.baseline.recall_at_1 != pytest.approx(
        baseline.recall_at_1
    )
    assert run.metadata.baseline_commit == BASELINE_COMMIT
    assert run.metadata.selected_split == "dev"
    assert run.metadata.case_count == 11
    assert run.metadata.effective_top_k == 10
    assert run.metadata.corpus_sha256 == experiment_fixture.corpus_hash

    assert len(experiment_fixture.factory.calls) == 1
    assert experiment_fixture.factory.calls[0]["top_k"] == 10
    assert experiment_fixture.factory.retriever is not None
    assert experiment_fixture.factory.retriever.queries == [
        case["query"] for case in experiment_fixture.cases
    ]
    assert len(scorer.calls) == 11
    assert all(len(call) == 10 for call in scorer.calls)
    for case, pairs in zip(experiment_fixture.cases, scorer.calls):
        assert all(pair[0] == case["query"] for pair in pairs)


def test_current_knowledge_base_matches_the_frozen_corpus_hash() -> None:
    knowledge_base = validate_knowledge_base(
        load_knowledge_base(PROJECT_ROOT / "data" / "knowledge_base.csv")
    )

    digest = compute_corpus_sha256(
        knowledge_base["faq_id"].astype(str).tolist(),
        knowledge_base["question"].astype(str).tolist(),
        knowledge_base["answer"].astype(str).tolist(),
    )

    assert digest == EXPECTED_CORPUS_SHA256


def test_non_dev_labels_are_not_materialized_or_scored(
    experiment_fixture: SimpleNamespace,
) -> None:
    hidden_query = "synthetic holdout content must stay unused"
    _write_csv(
        experiment_fixture.dataset_path,
        CASE_COLUMNS,
        [
            *experiment_fixture.cases,
            {
                "case_id": "",
                "query": hidden_query,
                "expected_faq_id": "faq_not_in_the_corpus",
                "intent": "",
                "confusion_group": "",
                "answerable": "invalid",
                "split": "test",
            },
        ],
    )
    scorer = RecordingScorer()

    run = _run(experiment_fixture, scorer=scorer)

    assert run.metadata.case_count == 11
    assert experiment_fixture.factory.retriever is not None
    assert hidden_query not in experiment_fixture.factory.retriever.queries
    assert all(
        query != hidden_query
        for call in scorer.calls
        for query, _ in call
    )


def test_scores_reorder_descending_and_classify_changes(
    experiment_fixture: SimpleNamespace,
) -> None:
    improve_query = experiment_fixture.cases[0]["query"]
    regress_query = experiment_fixture.cases[1]["query"]
    first_target = experiment_fixture.questions[0]

    def score_pairs(pairs: list[tuple[str, str]]) -> list[float]:
        query = pairs[0][0]
        if query == improve_query:
            return [
                100.0 if first_target in document else 10.0 - index
                for index, (_, document) in enumerate(pairs)
            ]
        if query == regress_query:
            return [
                -100.0 if first_target in document else 10.0 - index
                for index, (_, document) in enumerate(pairs)
            ]
        return [0.0] * len(pairs)

    run = _run(
        experiment_fixture,
        scorer=RecordingScorer(score_pairs),
    )
    cases = {case.case_id: case for case in run.cases}
    improved = cases["rescheduling_002"]
    regressed = cases["rescheduling_003"]

    assert improved.baseline_expected_rank == 4
    assert improved.reranked_expected_rank == 1
    assert improved.rank_change == 3
    assert improved.reciprocal_rank_change == pytest.approx(0.75)
    assert improved.classification == "improved"
    assert improved.reranker_top1_score == 100.0
    assert improved.reranker_top1_top2_margin == pytest.approx(90.0)
    assert [
        row.reranker_score for row in improved.reranked_ranking
    ] == sorted(
        [row.reranker_score for row in improved.reranked_ranking],
        reverse=True,
    )

    assert regressed.baseline_expected_rank == 1
    assert regressed.reranked_expected_rank == 10
    assert regressed.rank_change == -9
    assert regressed.classification == "regressed"
    assert run.metrics.comparison == ComparisonCounts(
        improved=1,
        regressed=1,
        unchanged=9,
    )


def test_equal_scores_preserve_chroma_order_and_all_candidates(
    experiment_fixture: SimpleNamespace,
) -> None:
    run = _run(experiment_fixture)

    for case in run.cases:
        baseline_ids = [
            row.retrieved_faq_id for row in case.baseline_ranking
        ]
        reranked_ids = [
            row.retrieved_faq_id for row in case.reranked_ranking
        ]
        assert reranked_ids == baseline_ids
        assert [
            row.baseline_rank for row in case.reranked_ranking
        ] == list(range(1, 11))
        assert {
            (row.retrieved_faq_id, row.document)
            for row in case.baseline_ranking
        } == {
            (row.retrieved_faq_id, row.document)
            for row in case.reranked_ranking
        }


def test_runner_collects_measured_scorer_report_after_all_queries(
    experiment_fixture: SimpleNamespace,
) -> None:
    events: list[str] = []
    versions = DependencyVersions(
        python="3.12.13",
        sentence_transformers="5.1.0",
        transformers="4.56.0",
        torch="2.8.0",
        huggingface_hub="0.34.0",
        numpy="2.3.0",
        tokenizers="0.22.0",
        safetensors="0.6.0",
    )

    class ReportingScorer(RecordingScorer):
        def score(self, pairs):
            events.append("score")
            return super().score(pairs)

        def report(self) -> RerankerReport:
            events.append("report")
            return RerankerReport(
                configuration=RerankerConfiguration(
                    model_name=MINILM_MODEL_NAME,
                    model_revision=MINILM_MODEL_REVISION,
                    device="cpu",
                    backend="torch",
                    dtype="float32",
                    max_length=512,
                    batch_size=8,
                    runtime_snapshot_bytes=493_000_000,
                    cpu_threads=4,
                    dependency_versions=versions,
                    download_time_included=False,
                ),
                measurements=RerankerMeasurements(
                    model_load_seconds=1.5,
                    first_query_latency_seconds=0.1,
                    total_reranker_latency_seconds=1.1,
                    median_query_latency_seconds=0.1,
                    p95_query_latency_seconds=0.15,
                    scored_query_count=11,
                    scored_pair_count=110,
                    rss_before_load_bytes=100,
                    rss_after_load_bytes=200,
                    approximate_peak_rss_bytes=250,
                ),
            )

    run = _run(experiment_fixture, scorer=ReportingScorer())

    assert events == ["score"] * 11 + ["report"]
    assert run.metadata.schema_version == "1.1"
    assert run.metadata.reranker is not None
    assert run.metadata.reranker.model_revision == MINILM_MODEL_REVISION
    assert run.metadata.reranker.dependency_versions == versions
    assert run.metadata.measurements is not None
    assert run.metadata.measurements.scored_query_count == 11
    assert run.metadata.measurements.scored_pair_count == 110


@pytest.mark.parametrize(
    ("scores", "message"),
    [
        ([0.0] * 9, "does not match candidates"),
        ([0.0] * 11, "does not match candidates"),
        ([0.0] * 9 + [float("nan")], "finite number"),
        ([0.0] * 9 + [float("inf")], "finite number"),
        ([0.0] * 9 + [float("-inf")], "finite number"),
        ([0.0] * 9 + [True], "finite number"),
    ],
)
def test_invalid_scorer_outputs_are_rejected(
    experiment_fixture: SimpleNamespace,
    scores: list[float],
    message: str,
) -> None:
    scorer = RecordingScorer(lambda pairs: scores)

    with pytest.raises(ValueError, match=message):
        _run(experiment_fixture, scorer=scorer)


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("misaligned", "misaligned"),
        ("incomplete", "incomplete candidate set"),
        ("duplicate", "duplicate FAQ candidate"),
        ("non_finite", "finite number"),
    ],
)
def test_malformed_or_duplicate_candidates_are_rejected_before_scoring(
    experiment_fixture: SimpleNamespace,
    failure: str,
    message: str,
) -> None:
    questions = experiment_fixture.questions[:10]

    class MalformedRetriever:
        def retrieve(self, question: str) -> RetrievalResult:
            documents = [f"Document {index}" for index in range(10)]
            metadatas = [
                {
                    "faq_id": build_faq_id(canonical),
                    "pregunta_original": canonical,
                }
                for canonical in questions
            ]
            distances = [index / 100 for index in range(10)]
            if failure == "misaligned":
                metadatas.pop()
            elif failure == "incomplete":
                documents.pop()
                metadatas.pop()
                distances.pop()
            elif failure == "duplicate":
                metadatas[1] = metadatas[0]
            else:
                distances[-1] = float("nan")
            return RetrievalResult(
                documents=documents,
                metadatas=metadatas,
                distances=distances,
            )

    scorer = RecordingScorer()

    with pytest.raises(ValueError, match=message):
        _run(
            experiment_fixture,
            scorer=scorer,
            retriever_factory=lambda **kwargs: MalformedRetriever(),
        )

    assert scorer.calls == []


@pytest.mark.parametrize("split", ["test", "all", "train", "", "DEV"])
def test_non_dev_splits_are_rejected_before_any_dependency(
    experiment_fixture: SimpleNamespace,
    split: str,
) -> None:
    case_loader = Mock(name="case_loader")
    retriever_factory = Mock(name="retriever_factory")
    scorer = Mock(name="scorer")

    with pytest.raises(ValueError, match="only accepts split='dev'"):
        run_semantic_reranking_experiment(
            dataset_path=experiment_fixture.dataset_path,
            knowledge_base_path=experiment_fixture.knowledge_base_path,
            embedding_model="example/e5-offline",
            scorer_name="fake/offline-scorer",
            scorer=scorer,
            split=split,
            expected_corpus_sha256=experiment_fixture.corpus_hash,
            retriever_factory=retriever_factory,
            case_loader=case_loader,
        )

    case_loader.assert_not_called()
    retriever_factory.assert_not_called()
    scorer.score.assert_not_called()


def test_corpus_hash_mismatch_fails_before_cases_retrieval_or_scoring(
    experiment_fixture: SimpleNamespace,
) -> None:
    case_loader = Mock(name="case_loader")
    retriever_factory = Mock(name="retriever_factory")
    scorer = Mock(name="scorer")

    with pytest.raises(ValueError, match="Corpus SHA-256"):
        run_semantic_reranking_experiment(
            dataset_path=experiment_fixture.dataset_path,
            knowledge_base_path=experiment_fixture.knowledge_base_path,
            embedding_model="example/e5-offline",
            scorer_name="fake/offline-scorer",
            scorer=scorer,
            expected_corpus_sha256="0" * 64,
            retriever_factory=retriever_factory,
            case_loader=case_loader,
        )

    case_loader.assert_not_called()
    retriever_factory.assert_not_called()
    scorer.score.assert_not_called()


def test_baseline_metric_drift_is_rejected(
    experiment_fixture: SimpleNamespace,
) -> None:
    wrong_baseline = replace(
        EXPECTED_BASELINE_METRICS,
        recall_at_1=0.0,
    )

    with pytest.raises(ValueError, match="recall_at_1"):
        _run(
            experiment_fixture,
            expected_baseline_metrics=wrong_baseline,
        )


def test_paired_json_has_the_exact_experimental_schema(
    experiment_fixture: SimpleNamespace,
    tmp_path: Path,
) -> None:
    run = _run(experiment_fixture)
    output_path = tmp_path / "artifacts" / "reranking.json"

    written = save_semantic_reranking_run(run, output_path)
    payload = json.loads(output_path.read_text(encoding="utf-8"))

    assert written == output_path
    assert output_path.read_text(encoding="utf-8").endswith("\n")
    assert set(payload) == {
        "metadata",
        "metrics",
        "confusion_groups",
        "macro_metrics",
        "cases",
    }
    assert set(payload["metadata"]) == {
        field.name for field in fields(RerankingMetadata)
    }
    assert payload["metadata"]["reranker"] is None
    assert payload["metadata"]["measurements"] is None
    assert set(payload["metrics"]) == {
        field.name for field in fields(RankingComparisonMetrics)
    }
    assert set(payload["metrics"]["baseline"]) == {
        field.name for field in fields(MetricSet)
    }
    assert set(payload["metrics"]["comparison"]) == {
        field.name for field in fields(ComparisonCounts)
    }
    assert set(payload["confusion_groups"][0]) == {
        field.name for field in fields(ConfusionGroupMetrics)
    }
    assert set(payload["macro_metrics"]) == {
        field.name for field in fields(MacroMetrics)
    }
    assert set(payload["macro_metrics"]["baseline"]) == {
        field.name for field in fields(MacroMetricSet)
    }
    assert set(payload["cases"][0]) == {
        field.name for field in fields(CaseComparison)
    }
    assert set(payload["cases"][0]["baseline_ranking"][0]) == {
        field.name for field in fields(BaselineRankingEntry)
    }
    assert set(payload["cases"][0]["reranked_ranking"][0]) == {
        field.name for field in fields(RerankedRankingEntry)
    }


def test_output_requires_json_without_creating_parent(
    experiment_fixture: SimpleNamespace,
    tmp_path: Path,
) -> None:
    run = _run(experiment_fixture)
    output_path = tmp_path / "missing" / "reranking.csv"

    with pytest.raises(ValueError, match=r"must end in \.json"):
        save_semantic_reranking_run(run, output_path)

    assert not output_path.parent.exists()


def test_command_routes_all_injected_dependencies(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, object] = {}
    output_path = tmp_path / "paired.json"
    scorer = RecordingScorer()
    retriever_factory = Mock(name="retriever_factory")
    fake_run = SimpleNamespace(
        metadata=SimpleNamespace(
            scorer_name=MINILM_MODEL_NAME,
            selected_split="dev",
            effective_top_k=10,
            requested_top_k=10,
        )
    )

    def scorer_factory(**kwargs: object) -> RecordingScorer:
        captured["scorer_factory"] = kwargs
        return scorer

    def experiment_runner(**kwargs: object):
        captured["runner"] = kwargs
        return fake_run

    def artifact_saver(run: object, path: Path) -> Path:
        captured["save"] = (run, path)
        return path

    exit_code = main(
        [
            "--embedding-model",
            "example/e5-offline",
            "--reranker-model",
            MINILM_MODEL_NAME,
            "--reranker-revision",
            MINILM_MODEL_REVISION,
            "--device",
            "cpu",
            "--backend",
            "torch",
            "--dtype",
            "float32",
            "--max-length",
            "512",
            "--batch-size",
            "4",
            "--dataset",
            "cases.csv",
            "--knowledge-base",
            "knowledge.csv",
            "--output",
            str(output_path),
        ],
        scorer_factory=scorer_factory,
        retriever_factory=retriever_factory,
        experiment_runner=experiment_runner,
        artifact_saver=artifact_saver,
    )

    assert exit_code == 0
    assert captured["scorer_factory"] == {
        "model_name": MINILM_MODEL_NAME,
        "revision": MINILM_MODEL_REVISION,
        "device": "cpu",
        "backend": "torch",
        "dtype": "float32",
        "max_length": 512,
        "batch_size": 4,
    }
    assert captured["runner"] == {
        "dataset_path": Path("cases.csv"),
        "knowledge_base_path": Path("knowledge.csv"),
        "embedding_model": "example/e5-offline",
        "scorer_name": MINILM_MODEL_NAME,
        "scorer": scorer,
        "split": "dev",
        "candidate_top_k": 10,
        "retriever_factory": retriever_factory,
    }
    assert captured["save"] == (fake_run, output_path)
    output = capsys.readouterr().out
    assert f"scorer={MINILM_MODEL_NAME}" in output
    assert f"revision={MINILM_MODEL_REVISION}" in output


@pytest.mark.parametrize("batch_size", ["0", "-1", "not-an-integer"])
def test_command_rejects_invalid_batch_size(batch_size: str) -> None:
    scorer_factory = Mock(name="scorer_factory")

    with pytest.raises(SystemExit):
        main(
            [
                "--batch-size",
                batch_size,
                "--output",
                "unused.json",
            ],
            scorer_factory=scorer_factory,
        )

    scorer_factory.assert_not_called()


def test_command_rejects_holdout_split_before_creating_adapter() -> None:
    scorer_factory = Mock(name="scorer_factory")

    with pytest.raises(SystemExit):
        main(
            [
                "--split",
                "test",
                "--output",
                "unused.json",
            ],
            scorer_factory=scorer_factory,
        )

    scorer_factory.assert_not_called()


def test_command_help_does_not_load_ml_integrations() -> None:
    script = """
import importlib.abc
import runpy
import sys

blocked = {
    "chromadb",
    "huggingface_hub",
    "sentence_transformers",
    "torch",
    "transformers",
}

class BlockedImportFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] in blocked:
            raise AssertionError(f"unexpected integration import: {fullname}")
        return None

sys.meta_path.insert(0, BlockedImportFinder())
sys.argv = ["run_semantic_reranking", "--help"]
runpy.run_module("scripts.run_semantic_reranking", run_name="__main__")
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
    assert "--split {dev}" in completed.stdout
    assert "--reranker-model" in completed.stdout
    assert "--reranker-revision" in completed.stdout
    assert "--batch-size" in completed.stdout


@pytest.mark.parametrize(
    "command",
    [
        [sys.executable, str(SCRIPT_PATH), "--help"],
        [
            sys.executable,
            "-m",
            "scripts.run_semantic_reranking",
            "--help",
        ],
    ],
)
def test_script_help_is_executable_from_path_and_module(
    command: list[str],
) -> None:
    environment = {
        **os.environ,
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }

    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "--reranker-model" in completed.stdout
