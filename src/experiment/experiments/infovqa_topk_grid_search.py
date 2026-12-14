"""Grid-search InfoVQA top-k settings using raw path scores."""

from __future__ import annotations

from src.experiment.experiments.infopathrag_hyperparameter_sensitivity import (
    run_experiments,
)
from src.utils.utils import REPO_ROOT


def main() -> None:
    run_experiments(
        normalizations=("raw",),
        default_output_dir=(
            f"{REPO_ROOT}/algorithm_results/InfoPathRAG/InfoVQA/"
            "topk_grid_search_raw"
        ),
        default_mode="topk",
    )


if __name__ == "__main__":
    main()
