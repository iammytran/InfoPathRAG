"""Run InfoVQA weight sensitivity using raw path scores."""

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
            "weights_sensitivity_raw"
        ),
        default_mode="weights",
    )


if __name__ == "__main__":
    main()
