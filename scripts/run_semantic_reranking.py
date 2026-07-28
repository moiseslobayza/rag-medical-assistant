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
from experiments.semantic_reranking.runner import (
    CANDIDATE_TOP_K,
    RetrieverFactory,
    run_semantic_reranking_experiment,
    save_semantic_reranking_run,
)
from src.config import DEFAULT_RAG_CONFIG


ScorerFactory = Callable[[str], CandidateScorer]
ExperimentRunner = Callable[..., SemanticRerankingRun]
ArtifactSaver = Callable[[SemanticRerankingRun, str | Path], Path]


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
        "--scorer-name",
        required=True,
        help="Stable name recorded for the injected reranking scorer.",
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
        print(
            "No semantic reranker scorer adapter is configured. "
            "Inject a scorer factory for this experimental harness.",
            file=sys.stderr,
        )
        return 2

    scorer = scorer_factory(arguments.scorer_name)
    run_experiment = experiment_runner or run_semantic_reranking_experiment
    save_artifact = artifact_saver or save_semantic_reranking_run
    run = run_experiment(
        dataset_path=arguments.dataset,
        knowledge_base_path=arguments.knowledge_base,
        embedding_model=arguments.embedding_model,
        scorer_name=arguments.scorer_name,
        scorer=scorer,
        split=arguments.split,
        candidate_top_k=CANDIDATE_TOP_K,
        retriever_factory=retriever_factory,
    )
    written_path = save_artifact(run, arguments.output)
    print(
        "Semantic reranking experiment completed: "
        f"scorer={run.metadata.scorer_name}, "
        f"split={run.metadata.selected_split}, "
        f"top_k={run.metadata.effective_top_k}/"
        f"{run.metadata.requested_top_k}"
    )
    print(f"Saved: {written_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
