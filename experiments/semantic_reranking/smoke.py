from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from numbers import Real
from pathlib import Path

from .contracts import (
    CandidateScorer,
    QueryDocumentPair,
    RerankerReport,
    RerankerSmokeRun,
    SmokePairResult,
)


SMOKE_SCHEMA_VERSION = "1.0"
SMOKE_MODE = "smoke_only"
SMOKE_PAIRS: tuple[QueryDocumentPair, ...] = (
    (
        "¿Cómo puedo cambiar la fecha de mi turno?",
        "Para reprogramar un turno, solicitá una nueva fecha disponible.",
    ),
    (
        "¿Cómo puedo cambiar la fecha de mi turno?",
        "Para cancelar un turno, avisá que no vas a asistir.",
    ),
    (
        "¿Cómo puedo cambiar la fecha de mi turno?",
        "Los estudios deben presentarse el día de la consulta.",
    ),
)

ReportProvider = Callable[[], RerankerReport]


def _validated_scores(
    raw_scores: Sequence[float],
    *,
    expected_count: int,
) -> list[float]:
    if isinstance(raw_scores, (str, bytes)):
        raise ValueError("Smoke scorer must return a one-dimensional score vector.")
    try:
        values = list(raw_scores)
    except TypeError as error:
        raise ValueError(
            "Smoke scorer must return a one-dimensional score vector."
        ) from error
    if len(values) != expected_count:
        raise ValueError(
            "Smoke scorer score count does not match the fixed pairs: "
            f"expected {expected_count}, got {len(values)}."
        )

    scores: list[float] = []
    for index, value in enumerate(values, start=1):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(
                f"Smoke score {index} must be a finite scalar."
            )
        score = float(value)
        if not math.isfinite(score):
            raise ValueError(
                f"Smoke score {index} must be a finite scalar."
            )
        scores.append(score)
    return scores


def run_reranker_smoke(
    *,
    scorer_name: str,
    scorer: CandidateScorer,
    pairs: Sequence[QueryDocumentPair] = SMOKE_PAIRS,
    report_provider: ReportProvider | None = None,
) -> RerankerSmokeRun:
    """Load-independent smoke orchestration over fixed, versioned pairs."""

    ordered_pairs = list(pairs)
    if not ordered_pairs:
        raise ValueError("Smoke pairs cannot be empty.")
    for query, document in ordered_pairs:
        if not query.strip() or not document.strip():
            raise ValueError("Smoke queries and documents cannot be empty.")

    scores = _validated_scores(
        scorer.score(ordered_pairs),
        expected_count=len(ordered_pairs),
    )
    provider = report_provider
    if provider is None:
        candidate = getattr(scorer, "report", None)
        if not callable(candidate):
            raise ValueError("Smoke scorer must expose a report method.")
        provider = candidate
    report = provider()
    if report.measurements.scored_query_count != 1:
        raise ValueError(
            "Smoke report must contain exactly one scored query batch."
        )
    if report.measurements.scored_pair_count != len(ordered_pairs):
        raise ValueError(
            "Smoke report pair count does not match the fixed pairs."
        )

    return RerankerSmokeRun(
        schema_version=SMOKE_SCHEMA_VERSION,
        mode=SMOKE_MODE,
        scorer_name=scorer_name,
        pair_count=len(ordered_pairs),
        pairs=[
            SmokePairResult(
                pair_index=index,
                query=query,
                document=document,
                score=score,
            )
            for index, ((query, document), score) in enumerate(
                zip(ordered_pairs, scores),
                start=1,
            )
        ],
        reranker=report.configuration,
        measurements=report.measurements,
    )


def save_reranker_smoke_run(
    run: RerankerSmokeRun,
    output_path: str | Path,
) -> Path:
    """Persist a strict UTF-8 JSON smoke artifact."""

    output = Path(output_path)
    if output.suffix.casefold() != ".json":
        raise ValueError("Smoke output path must end in .json.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            run.to_dict(),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return output
