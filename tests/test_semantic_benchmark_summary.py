from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from scripts.summarize_semantic_benchmark import (
    ArtifactValidationError,
    format_benchmark_summary,
    load_benchmark_summary,
    main,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "summarize_semantic_benchmark.py"
MODEL = "intfloat/multilingual-e5-small"
CORPUS_HASH = "ab" * 32


@pytest.fixture
def valid_artifact() -> dict[str, object]:
    rankings = [
        {
            "case_id": "dev_case_001",
            "rank": rank,
            "retrieved_faq_id": (
                "faq_puedo_reprogramar_mi_turno"
                if rank == 1
                else f"faq_other_{rank}"
            ),
            "retrieved_question": (
                "¿Puedo reprogramar mi turno?"
                if rank == 1
                else f"Otra pregunta frecuente {rank}"
            ),
            "distance": rank / 10,
            "similarity": 1.0 - (rank / 10),
            "is_expected_target": rank == 1,
        }
        for rank in range(1, 11)
    ]
    return {
        "metadata": {
            "model": MODEL,
            "requested_top_k": 10,
            "effective_top_k": 10,
            "corpus_sha256": CORPUS_HASH,
            "document_count": 20,
            "dataset_schema_version": "1.0",
            "selected_split": "dev",
        },
        "metrics": [
            {
                "model": MODEL,
                "split": "dev",
                "recall_at_1": 1.0,
                "recall_at_3": 1.0,
                "recall_at_5": 1.0,
                "recall_at_10": 1.0,
                "mrr_at_10": 1.0,
                "answerable_cases": 1,
                "misses": 0,
            }
        ],
        "case_results": [
            {
                "case_id": "dev_case_001",
                "split": "dev",
                "intent": "appointment_rescheduling",
                "confusion_group": "appointment_cancellation_rescheduling",
                "query": "Quiero cambiar la fecha del turno",
                "expected_faq_id": "faq_puedo_reprogramar_mi_turno",
                "expected_rank": 1,
                "hit_at_1": True,
                "hit_at_3": True,
                "hit_at_5": True,
                "hit_at_10": True,
                "reciprocal_rank": 1.0,
                "top1_distance": 0.1,
                "top1_similarity": 0.9,
                "top1_top2_margin": 0.1,
            }
        ],
        "rankings": rankings,
    }


def _write_artifact(
    path: Path,
    payload: dict[str, object],
) -> Path:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    return path


def _load(
    tmp_path: Path,
    payload: dict[str, object],
):
    return load_benchmark_summary(
        _write_artifact(tmp_path / "benchmark.json", payload),
        expected_model=MODEL,
        expected_split="dev",
        expected_top_k=10,
    )


def test_valid_artifact_produces_exact_compact_summary(
    valid_artifact: dict[str, object],
    tmp_path: Path,
) -> None:
    summary = _load(tmp_path, valid_artifact)

    assert summary.model == MODEL
    assert summary.selected_split == "dev"
    assert summary.requested_top_k == 10
    assert summary.effective_top_k == 10
    assert summary.corpus_sha256 == CORPUS_HASH
    assert format_benchmark_summary(summary) == (
        "Semantic retrieval benchmark"
        f" | model={MODEL}"
        " | split=dev"
        " | Recall@1=1.000000"
        " | Recall@3=1.000000"
        " | Recall@5=1.000000"
        " | Recall@10=1.000000"
        " | MRR@10=1.000000"
        " | misses=0"
        f" | corpus_sha256={CORPUS_HASH}"
    )


def test_zero_quality_metrics_are_valid_and_do_not_create_a_gate(
    valid_artifact: dict[str, object],
    tmp_path: Path,
) -> None:
    payload = deepcopy(valid_artifact)
    metrics = payload["metrics"][0]  # type: ignore[index]
    for field in (
        "recall_at_1",
        "recall_at_3",
        "recall_at_5",
        "recall_at_10",
        "mrr_at_10",
    ):
        metrics[field] = 0.0
    metrics["misses"] = 1
    case_result = payload["case_results"][0]  # type: ignore[index]
    case_result["expected_faq_id"] = "faq_not_retrieved_in_top_10"
    case_result["expected_rank"] = None
    for field in ("hit_at_1", "hit_at_3", "hit_at_5", "hit_at_10"):
        case_result[field] = False
    case_result["reciprocal_rank"] = 0.0
    for row in payload["rankings"]:  # type: ignore[union-attr]
        row["is_expected_target"] = False

    summary = _load(tmp_path, payload)

    assert summary.metrics[0].recall_at_1 == 0.0
    assert summary.metrics[0].mrr_at_10 == 0.0
    assert summary.metrics[0].misses == 1


def test_null_metrics_are_valid_without_answerable_cases(
    valid_artifact: dict[str, object],
    tmp_path: Path,
) -> None:
    payload = deepcopy(valid_artifact)
    metrics = payload["metrics"][0]  # type: ignore[index]
    for field in (
        "recall_at_1",
        "recall_at_3",
        "recall_at_5",
        "recall_at_10",
        "mrr_at_10",
    ):
        metrics[field] = None
    metrics["answerable_cases"] = 0
    metrics["misses"] = 0
    case_result = payload["case_results"][0]  # type: ignore[index]
    case_result["expected_faq_id"] = None
    case_result["expected_rank"] = None
    for field in ("hit_at_1", "hit_at_3", "hit_at_5", "hit_at_10"):
        case_result[field] = None
    case_result["reciprocal_rank"] = None
    for row in payload["rankings"]:  # type: ignore[union-attr]
        row["is_expected_target"] = None

    summary = _load(tmp_path, payload)

    assert summary.metrics[0].answerable_cases == 0
    assert "Recall@1=n/a" in format_benchmark_summary(summary)
    assert "MRR@10=n/a" in format_benchmark_summary(summary)


@pytest.mark.parametrize(
    ("expected", "value", "message"),
    [
        ("model", "different/model", "Expected model"),
        ("split", "test", "Expected split"),
        ("top_k", 12, "Expected requested Top-K"),
    ],
)
def test_expected_workflow_configuration_is_enforced(
    valid_artifact: dict[str, object],
    tmp_path: Path,
    expected: str,
    value: object,
    message: str,
) -> None:
    path = _write_artifact(tmp_path / "benchmark.json", valid_artifact)
    arguments = {
        "expected_model": MODEL,
        "expected_split": "dev",
        "expected_top_k": 10,
    }
    arguments[f"expected_{expected}"] = value

    with pytest.raises(ArtifactValidationError, match=message):
        load_benchmark_summary(path, **arguments)


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("{", "Invalid JSON"),
        ('{"metadata": {}, "metadata": {}}', "Duplicate JSON key"),
        ("[NaN]", "Non-finite JSON number"),
        ("[]", "artifact must be a JSON object"),
    ],
)
def test_invalid_json_shapes_are_rejected(
    tmp_path: Path,
    source: str,
    message: str,
) -> None:
    path = tmp_path / "invalid.json"
    path.write_text(source, encoding="utf-8")

    with pytest.raises(ArtifactValidationError, match=message):
        load_benchmark_summary(path)


def test_invalid_utf8_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "invalid-utf8.json"
    path.write_bytes(b"\xff\xfe")

    with pytest.raises(ArtifactValidationError, match="Invalid JSON"):
        load_benchmark_summary(path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("recall_at_1", 1.1, "Aggregate recall_at_1"),
        ("recall_at_3", 0.5, "Aggregate recall_at_3"),
        ("answerable_cases", True, "must be an integer"),
        ("misses", 2, "Aggregate counts"),
    ],
)
def test_invalid_metric_values_are_rejected(
    valid_artifact: dict[str, object],
    tmp_path: Path,
    field: str,
    value: object,
    message: str,
) -> None:
    payload = deepcopy(valid_artifact)
    payload["metrics"][0][field] = value  # type: ignore[index]

    with pytest.raises(ArtifactValidationError, match=message):
        _load(tmp_path, payload)


def test_recall_at_10_must_match_misses(
    valid_artifact: dict[str, object],
    tmp_path: Path,
) -> None:
    payload = deepcopy(valid_artifact)
    payload["metrics"][0]["misses"] = 1  # type: ignore[index]

    with pytest.raises(ArtifactValidationError, match="Aggregate counts"):
        _load(tmp_path, payload)


def test_aggregate_metrics_must_match_case_results(
    valid_artifact: dict[str, object],
    tmp_path: Path,
) -> None:
    payload = deepcopy(valid_artifact)
    payload["metrics"][0]["recall_at_1"] = 0.0  # type: ignore[index]

    with pytest.raises(ArtifactValidationError, match="Aggregate recall_at_1"):
        _load(tmp_path, payload)


def test_case_result_rank_must_match_full_ranking(
    valid_artifact: dict[str, object],
    tmp_path: Path,
) -> None:
    payload = deepcopy(valid_artifact)
    payload["case_results"][0]["expected_rank"] = 2  # type: ignore[index]

    with pytest.raises(ArtifactValidationError, match="expected_rank is inconsistent"):
        _load(tmp_path, payload)


def test_case_results_cannot_mix_in_the_test_split(
    valid_artifact: dict[str, object],
    tmp_path: Path,
) -> None:
    payload = deepcopy(valid_artifact)
    payload["case_results"][0]["split"] = "test"  # type: ignore[index]

    with pytest.raises(ArtifactValidationError, match="does not match"):
        _load(tmp_path, payload)


@pytest.mark.parametrize("failure", ["incomplete", "similarity"])
def test_invalid_rankings_are_rejected(
    valid_artifact: dict[str, object],
    tmp_path: Path,
    failure: str,
) -> None:
    payload = deepcopy(valid_artifact)
    if failure == "incomplete":
        payload["rankings"].pop()  # type: ignore[union-attr]
        message = "Incomplete or unordered ranking"
    else:
        payload["rankings"][0]["similarity"] = 0.5  # type: ignore[index]
        message = "must equal 1 - distance"

    with pytest.raises(ArtifactValidationError, match=message):
        _load(tmp_path, payload)


def test_cli_prints_summary_and_returns_success(
    valid_artifact: dict[str, object],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = _write_artifact(tmp_path / "benchmark.json", valid_artifact)

    exit_code = main(
        [
            str(path),
            "--expected-model",
            MODEL,
            "--expected-split",
            "dev",
            "--expected-top-k",
            "10",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Recall@1=1.000000" in captured.out
    assert f"corpus_sha256={CORPUS_HASH}" in captured.out
    assert captured.err == ""


def test_cli_returns_failure_for_an_invalid_artifact(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "invalid.json"
    path.write_text("{}", encoding="utf-8")

    exit_code = main(
        [
            str(path),
            "--expected-model",
            MODEL,
            "--expected-split",
            "dev",
            "--expected-top-k",
            "10",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "Invalid semantic benchmark artifact" in captured.err


def test_script_help_runs_with_only_the_standard_library() -> None:
    completed = subprocess.run(
        [sys.executable, "-S", str(SCRIPT_PATH), "--help"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "--expected-model" in completed.stdout
    assert "--expected-split {dev,test,all}" in completed.stdout
    assert "--expected-top-k" in completed.stdout
