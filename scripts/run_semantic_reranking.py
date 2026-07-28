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
    SemanticRerankingRun,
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
        "--embedding-model",
        default=DEFAULT_RAG_CONFIG.embedding_model,
        help="Exact embedding model used to construct the Chroma baseline.",
    )
    parser.add_argument(
        "--reranker-model",
        choices=(MINILM_MODEL_NAME,),
        default=MINILM_MODEL_NAME,
    )
    parser.add_argument(
        "--reranker-revision",
        choices=(MINILM_MODEL_REVISION,),
        default=MINILM_MODEL_REVISION,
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
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    scorer_factory: ScorerFactory | None = None,
    retriever_factory: RetrieverFactory | None = None,
    experiment_runner: ExperimentRunner | None = None,
    artifact_saver: ArtifactSaver | None = None,
) -> int:
    arguments = build_argument_parser().parse_args(argv)
    if scorer_factory is None:
        from experiments.semantic_reranking.huggingface import (
            MiniLMCrossEncoderScorer,
        )

        scorer_factory = MiniLMCrossEncoderScorer

    scorer = scorer_factory(
        model_name=arguments.reranker_model,
        revision=arguments.reranker_revision,
        device=arguments.device,
        backend=arguments.backend,
        dtype=arguments.dtype,
        max_length=arguments.max_length,
        batch_size=arguments.batch_size,
    )
    run_experiment = experiment_runner or run_semantic_reranking_experiment
    save_artifact = artifact_saver or save_semantic_reranking_run
    run = run_experiment(
        dataset_path=arguments.dataset,
        knowledge_base_path=arguments.knowledge_base,
        embedding_model=arguments.embedding_model,
        scorer_name=arguments.reranker_model,
        scorer=scorer,
        split=arguments.split,
        candidate_top_k=CANDIDATE_TOP_K,
        retriever_factory=retriever_factory,
    )
    written_path = save_artifact(run, arguments.output)
    print(
        "Semantic reranking experiment completed: "
        f"scorer={run.metadata.scorer_name}, "
        f"revision={arguments.reranker_revision}, "
        f"split={run.metadata.selected_split}, "
        f"top_k={run.metadata.effective_top_k}/"
        f"{run.metadata.requested_top_k}"
    )
    print(f"Saved: {written_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
