"""Run the combined InfoVQA weight/top-k study using raw path scores.

Use the dedicated weights and grid-search modules to run either study alone.
"""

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
            "hyperparameter_sensitivity_raw"
        ),
    )


if __name__ == "__main__":
    main()
