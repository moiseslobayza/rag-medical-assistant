from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

if __package__ in {None, ""}:
    project_root = str(Path(__file__).resolve().parents[1])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from experiments.semantic_reranking.contracts import (
    CandidateScorer,
    RerankerSmokeRun,
    SemanticRerankingRun,
)
from experiments.semantic_reranking.gte import (
    GTE_CODE_REPOSITORY,
    GTE_CODE_REVISION,
    GTE_MODEL_NAME,
    GTE_MODEL_REVISION,
)
from experiments.semantic_reranking.huggingface import (
    DEFAULT_BATCH_SIZE,
    MINILM_BACKEND,
    MINILM_DEVICE,
    MINILM_DTYPE,
    MINILM_MAX_LENGTH,
    MINILM_MODEL_NAME,
    MINILM_MODEL_REVISION,
)
from experiments.semantic_reranking.runner import (
    CANDIDATE_TOP_K,
    RetrieverFactory,
    run_semantic_reranking_experiment,
    save_semantic_reranking_run,
)
from src.config import DEFAULT_RAG_CONFIG


ScorerFactory = Callable[..., CandidateScorer]
ExperimentRunner = Callable[..., SemanticRerankingRun]
ArtifactSaver = Callable[[SemanticRerankingRun, str | Path], Path]
SmokeRunner = Callable[..., RerankerSmokeRun]
SmokeSaver = Callable[[RerankerSmokeRun, str | Path], Path]

SCORER_MINILM = "minilm"
SCORER_GTE = "gte"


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
        description=(
            "Compare the versioned Chroma dev baseline with an injected "
            "semantic reranker."
        )
    )
    parser.add_argument(
        "--scorer",
        choices=(SCORER_MINILM, SCORER_GTE),
        default=SCORER_MINILM,
        help="Pinned scorer adapter to load (default: minilm).",
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_RAG_CONFIG.embedding_model,
        help="Exact embedding model used to construct the Chroma baseline.",
    )
    parser.add_argument(
        "--reranker-model",
        choices=(MINILM_MODEL_NAME, GTE_MODEL_NAME),
        default=None,
        help="Optional explicit model pin; must match --scorer.",
    )
    parser.add_argument(
        "--reranker-revision",
        choices=(MINILM_MODEL_REVISION, GTE_MODEL_REVISION),
        default=None,
        help="Optional explicit model commit; must match --scorer.",
    )
    parser.add_argument(
        "--device",
        choices=(MINILM_DEVICE,),
        default=MINILM_DEVICE,
    )
    parser.add_argument(
        "--backend",
        choices=(MINILM_BACKEND,),
        default=MINILM_BACKEND,
    )
    parser.add_argument(
        "--dtype",
        choices=(MINILM_DTYPE,),
        default=MINILM_DTYPE,
    )
    parser.add_argument(
        "--max-length",
        type=int,
        choices=(MINILM_MAX_LENGTH,),
        default=MINILM_MAX_LENGTH,
    )
    parser.add_argument(
        "--batch-size",
        type=_positive_integer,
        default=DEFAULT_BATCH_SIZE,
        help=(
            "Conservative pairs per CPU batch; Top-10 uses two batches "
            f"(default: {DEFAULT_BATCH_SIZE})."
        ),
    )
    parser.add_argument(
        "--split",
        choices=("dev",),
        default="dev",
        help="Only the development split is permitted.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/evaluation/semantic_retrieval_cases.csv"),
    )
    parser.add_argument(
        "--knowledge-base",
        type=Path,
        default=DEFAULT_RAG_CONFIG.knowledge_base_path,
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination for the paired JSON artifact.",
    )
    parser.add_argument(
        "--smoke-only",
        action="store_true",
        help=(
            "Load the selected scorer and score fixed pairs without reading "
            "the benchmark dataset, knowledge base, or retrieval index."
        ),
    )
    return parser


def _pinned_scorer_selection(
    *,
    scorer: str,
    requested_model: str | None,
    requested_revision: str | None,
) -> tuple[str, str]:
    if scorer == SCORER_MINILM:
        expected_model = MINILM_MODEL_NAME
        expected_revision = MINILM_MODEL_REVISION
    elif scorer == SCORER_GTE:
        expected_model = GTE_MODEL_NAME
        expected_revision = GTE_MODEL_REVISION
    else:
        raise ValueError(f"Unsupported scorer: {scorer}")

    if requested_model is not None and requested_model != expected_model:
        raise ValueError(
            f"--reranker-model must match --scorer {scorer}: "
            f"{expected_model}"
        )
    if (
        requested_revision is not None
        and requested_revision != expected_revision
    ):
        raise ValueError(
            f"--reranker-revision must match --scorer {scorer}: "
            f"{expected_revision}"
        )
    return expected_model, expected_revision


def _default_scorer_factory(scorer: str) -> ScorerFactory:
    if scorer == SCORER_MINILM:
        from experiments.semantic_reranking.huggingface import (
            MiniLMCrossEncoderScorer,
        )

        return MiniLMCrossEncoderScorer
    if scorer == SCORER_GTE:
        from experiments.semantic_reranking.gte import (
            GTECrossEncoderScorer,
        )

        return GTECrossEncoderScorer
    raise ValueError(f"Unsupported scorer: {scorer}")


def main(
    argv: Sequence[str] | None = None,
    *,
    scorer_factory: ScorerFactory | None = None,
    retriever_factory: RetrieverFactory | None = None,
    experiment_runner: ExperimentRunner | None = None,
    artifact_saver: ArtifactSaver | None = None,
    smoke_runner: SmokeRunner | None = None,
    smoke_saver: SmokeSaver | None = None,
) -> int:
    parser = build_argument_parser()
    arguments = parser.parse_args(argv)
    try:
        model_name, model_revision = _pinned_scorer_selection(
            scorer=arguments.scorer,
            requested_model=arguments.reranker_model,
            requested_revision=arguments.reranker_revision,
        )
    except ValueError as error:
        parser.error(str(error))

    if scorer_factory is None:
        scorer_factory = _default_scorer_factory(arguments.scorer)

    scorer_arguments: dict[str, object] = {
        "model_name": model_name,
        "revision": model_revision,
        "device": arguments.device,
        "backend": arguments.backend,
        "dtype": arguments.dtype,
        "max_length": arguments.max_length,
        "batch_size": arguments.batch_size,
    }
    if arguments.scorer == SCORER_GTE:
        scorer_arguments.update(
            {
                "code_repository": GTE_CODE_REPOSITORY,
                "code_revision": GTE_CODE_REVISION,
            }
        )
    scorer = scorer_factory(**scorer_arguments)

    if arguments.smoke_only:
        if smoke_runner is None:
            from experiments.semantic_reranking.smoke import (
                run_reranker_smoke,
            )

            smoke_runner = run_reranker_smoke
        if smoke_saver is None:
            from experiments.semantic_reranking.smoke import (
                save_reranker_smoke_run,
            )

            smoke_saver = save_reranker_smoke_run
        smoke_run = smoke_runner(
            scorer_name=model_name,
            scorer=scorer,
        )
        written_path = smoke_saver(smoke_run, arguments.output)
        print(
            "Semantic reranker smoke completed: "
            f"scorer={arguments.scorer}, "
            f"model={model_name}, "
            f"revision={model_revision}, "
            f"pairs={smoke_run.pair_count}"
        )
        print(f"Saved: {written_path}")
        return 0

    run_experiment = experiment_runner or run_semantic_reranking_experiment
    save_artifact = artifact_saver or save_semantic_reranking_run
    run = run_experiment(
        dataset_path=arguments.dataset,
        knowledge_base_path=arguments.knowledge_base,
        embedding_model=arguments.embedding_model,
        scorer_name=model_name,
        scorer=scorer,
        split=arguments.split,
        candidate_top_k=CANDIDATE_TOP_K,
        retriever_factory=retriever_factory,
    )
    written_path = save_artifact(run, arguments.output)
    print(
        "Semantic reranking experiment completed: "
        f"scorer={run.metadata.scorer_name}, "
        f"revision={model_revision}, "
        f"split={run.metadata.selected_split}, "
        f"top_k={run.metadata.effective_top_k}/"
        f"{run.metadata.requested_top_k}"
    )
    print(f"Saved: {written_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
