"""Shared implementation for InfoPathRAG InfoVQA sensitivity experiments.

This is separate from the legacy LILaC visualization script. It evaluates
only the ``root_tile_facts`` path variant, writes aggregate CSV summaries,
and creates plots from those summaries.

Weights are ordered as (fact, tile, root).
Top-k values are searched for root_k, tile_k, and top_entry_k.
final_k is held fixed at its CLI default.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import uuid
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

from src.experiment.experiments.infopathrag_ablation import _configure_logging, _run
from src.lilac.retriever.my_retriever import MyRetriever
from src.utils.utils import REPO_ROOT


TOP_K_VALUES = (2, 4, 8, 16, 32, 64, 128, 256, 512)
WEIGHT_TICKS = 10

NORMALIZATIONS = ("raw", "query_zscore")
LOGGER = logging.getLogger("infopathrag_ablation")


def _parser(
    output_dir: str | None = None,
    default_mode: str = "both",
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("weights", "topk", "both"), default=default_mode
    )
    parser.add_argument(
        "--qa-path",
        default=os.path.join(REPO_ROOT, "datasets", "InfoVQA", "QAs_test.json"),
    )
    parser.add_argument(
        "--output-dir",
        default=output_dir or os.path.join(
            REPO_ROOT,
            "algorithm_results",
            "InfoPathRAG",
            "InfoVQA",
            "hyperparameter_sensitivity",
        ),
    )
    parser.add_argument("--root-k", type=int, default=100)
    parser.add_argument("--tile-k", type=int, default=100)
    parser.add_argument("--top-entry-k", type=int, default=70)
    parser.add_argument("--final-k", type=int, default=30)
    parser.add_argument(
        "--single-top-k",
        action="store_true",
        help=(
            "Run one top-k configuration from --root-k, --tile-k, and "
            "--top-entry-k, and write per-query JSONL artifacts."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume a full top-k grid search from its summary checkpoint or "
            "completed configurations in the experiment log."
        ),
    )
    parser.add_argument(
        "--resume-log",
        type=Path,
        help="Log to read completed configurations from when no checkpoint exists.",
    )
    parser.add_argument("--missing-path-policy", choices=("error", "skip"), default="error")
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Only run experiments and write CSV summaries.",
    )
    return parser


def _validate_weights(weights: tuple[float, float, float]) -> None:
    if len(weights) != 3 or any(value < 0 for value in weights):
        raise ValueError(f"Invalid weights: {weights}")
    if abs(sum(weights) - 1.0) > 1e-8:
        raise ValueError(f"Weights must sum to 1: {weights}")


def _make_args(
    base: argparse.Namespace,
    output_dir: Path,
    root_k: int,
    tile_k: int,
    top_entry_k: int,
    final_k: int,
):
    args = SimpleNamespace(**vars(base))
    args.output_dir = str(output_dir)
    args.root_k = root_k
    args.tile_k = tile_k
    args.top_entry_k = top_entry_k
    args.final_k = final_k
    args.path_reranking = True
    args.tree_only = False
    args.root_tile_only = True
    args.variants = ("root_tile_facts",)
    args.weights_file = None
    return args


def _make_retriever(
    root_k: int,
    tile_k: int,
    final_k: int,
    config_path: Path | None = None,
) -> MyRetriever:
    run_name = (
        f"infopathrag_topk_grid_{uuid.uuid4().hex}"
        if config_path is not None
        else f"infopathrag_sensitivity_root{root_k}_tile{tile_k}_final{final_k}"
    )
    return MyRetriever(
        **(
            {"config_path": str(config_path)}
            if config_path is not None
            else {}
        ),
        cli_args=[
            "--run_mode", "infopathrag",
            "--target_dataset", "InfoVQA",
            "--run_name", run_name,
            "--force_overwrite", "True",
        ]
    )


def _run_one(
    base_args: argparse.Namespace,
    output_dir: Path,
    name: str,
    weights: tuple[float, float, float],
    normalization: str,
    root_k: int,
    tile_k: int,
    top_entry_k: int,
    final_k: int,
    retriever: MyRetriever,
    base_results: dict | None,
    write_detailed_artifacts: bool = False,
) -> tuple[dict, dict | None]:
    _validate_weights(weights)
    args = _make_args(
        base_args, output_dir, root_k, tile_k, top_entry_k, final_k
    )
    args.normalization = normalization
    reused = base_results is not None
    summaries, logs, base_results = _run(
        args,
        weights=weights,
        retriever=retriever,
        base_results=base_results,
        variants=("root_tile_facts",),
        write_detailed_artifacts=write_detailed_artifacts,
    )
    summary = dict(summaries[0])
    summary.update({
        "experiment": "InfoPathRAG_InfoVQA_hyperparameter_sensitivity",
        "configuration": name,
        "weights_order": ["fact", "tile", "root"],
        "weights": list(weights),
        "normalization": normalization,
        "top_k_order": ["root_k", "tile_k", "top_entry_k", "final_k"],
        "top_k": [root_k, tile_k, top_entry_k, final_k],
        "candidate_set_reused_for_configuration": reused,
    })
    return summary, base_results


def _configuration_label(row: dict, experiment: str) -> str:
    return row["configuration"]


def _plot_results(
    results: list[dict],
    output_dir: Path,
    experiment: str,
    normalizations: tuple[str, ...] = NORMALIZATIONS,
) -> None:
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = ("Recall@1", "MRR@3")
    fig, axes = plt.subplots(1, 2, figsize=(16, 5), sharey=True)
    for ax, metric in zip(axes, metrics):
        for normalization in normalizations:
            rows = [
                row for row in results
                if row["normalization"] == normalization
            ]
            if experiment == "topk" and len(rows) > 20:
                rows = sorted(
                    rows,
                    key=lambda row: row["Recall@1"],
                    reverse=True,
                )[:20]
            else:
                rows.sort(key=lambda row: row["configuration"])
            labels = [_configuration_label(row, experiment) for row in rows]
            values = [row[metric] for row in rows]
            ax.plot(labels, values, marker="o", label=normalization)
        ax.set_title(metric)
        ax.set_ylabel(metric)
        ax.set_xlabel("Configuration")
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", rotation=35)
    axes[0].legend()
    fig.suptitle(f"InfoPathRAG InfoVQA {experiment}")
    fig.tight_layout()
    fig.savefig(
        output_dir / f"{experiment.lower()}_metrics.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)


def _plot_combined_results(
    results_by_experiment: dict[str, list[dict]],
    output_dir: Path,
    normalizations: tuple[str, ...],
) -> None:
    import matplotlib.pyplot as plt

    metrics = ("Recall@1", "MRR@3")
    fig, axes = plt.subplots(1, 2, figsize=(18, 6), sharey=True)
    for ax, experiment in zip(axes, ("topk", "weights")):
        results = results_by_experiment[experiment]
        for normalization in normalizations:
            rows = sorted(
                (
                    row for row in results
                    if row["normalization"] == normalization
                ),
                key=lambda row: row["configuration"],
            )
            labels = [_configuration_label(row, experiment) for row in rows]
            for metric in metrics:
                ax.plot(
                    labels,
                    [row[metric] for row in rows],
                    marker="o",
                    label=f"{metric} ({normalization})",
                )
        ax.set_title(experiment.upper())
        ax.set_xlabel("Configuration")
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", rotation=35)
    axes[0].set_ylabel("Score")
    axes[1].legend()
    fig.suptitle("InfoPathRAG InfoVQA hyperparameter sensitivity")
    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_dir / "hyperparameter_sensitivity_metrics.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)


def _write_csv(results: list[dict], path: Path) -> None:
    fieldnames = list(dict.fromkeys(
        key for result in results for key in result
    ))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow({
                key: json.dumps(value, ensure_ascii=False)
                if isinstance(value, (dict, list, tuple))
                else value
                for key, value in result.items()
            })
    os.replace(temporary_path, path)


def _topk_configurations(
    single_configuration: tuple[int, int, int] | None = None,
) -> list[tuple[str, int, int, int]]:
    if single_configuration is not None:
        root_k, tile_k, top_entry_k = single_configuration
        return [
            (
                f"r{root_k}_t{tile_k}_e{top_entry_k}",
                root_k,
                tile_k,
                top_entry_k,
            )
        ]
    return [
        (f"r{root_k}_t{tile_k}_e{top_entry_k}", root_k, tile_k, top_entry_k)
        for root_k, tile_k, top_entry_k in product(TOP_K_VALUES, repeat=3)
    ]


def _weight_configurations() -> list[
    tuple[str, tuple[float, float, float]]
]:
    configurations = []
    for fact_ticks in range(WEIGHT_TICKS, -1, -1):
        for tile_ticks in range(WEIGHT_TICKS - fact_ticks, -1, -1):
            root_ticks = WEIGHT_TICKS - fact_ticks - tile_ticks
            weights = (
                fact_ticks / WEIGHT_TICKS,
                tile_ticks / WEIGHT_TICKS,
                root_ticks / WEIGHT_TICKS,
            )
            fact, tile, root = weights
            name = f"f{fact:.1f}_t{tile:.1f}_r{root:.1f}"
            configurations.append((name, weights))
    return configurations


def _read_checkpoint_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []

    structured_fields = {
        "k",
        "top_k",
        "top_k_order",
        "weights",
        "weights_order",
    }
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as csv_file:
        for row in csv.DictReader(csv_file):
            for field in structured_fields:
                if row.get(field):
                    row[field] = json.loads(row[field])
            for field in ("Recall@1", "MRR@3"):
                if row.get(field):
                    row[field] = float(row[field])
            rows.append(row)
    return rows


def _resume_topk_results(
    configurations: list[tuple[str, int, int, int]],
    normalizations: tuple[str, ...],
    final_k: int,
    checkpoint_path: Path,
    log_path: Path,
) -> list[dict]:
    expected = {
        (name, normalization): (root_k, tile_k, top_entry_k)
        for name, root_k, tile_k, top_entry_k in configurations
        for normalization in normalizations
    }
    recovered = {}

    for row in _read_checkpoint_rows(checkpoint_path):
        key = (row.get("configuration"), row.get("normalization"))
        if key not in expected:
            continue
        expected_top_k = [*expected[key], final_k]
        if row.get("top_k") != expected_top_k:
            raise ValueError(
                f"Checkpoint row {key!r} has top_k={row.get('top_k')!r}; "
                f"expected {expected_top_k!r}."
            )
        recovered[key] = row

    if log_path.is_file():
        completion_pattern = re.compile(
            r"Completed top-k configuration=(\d+)/(\d+) "
            r"name=(\S+) root_k=(\d+) tile_k=(\d+) "
            r"top_entry_k=(\d+) final_k=(\d+) normalization=(\S+) "
            r"Recall@1=([0-9.]+) MRR@3=([0-9.]+)"
        )
        with log_path.open(encoding="utf-8", errors="replace") as log_file:
            for line in log_file:
                match = completion_pattern.search(line)
                if not match:
                    continue
                index, total = int(match[1]), int(match[2])
                name, normalization = match[3], match[8]
                key = (name, normalization)
                if (
                    total != len(configurations)
                    or not 1 <= index <= len(configurations)
                    or key not in expected
                    or int(match[7]) != final_k
                    or key in recovered
                ):
                    continue

                root_k, tile_k, top_entry_k = expected[key]
                if (
                    (int(match[4]), int(match[5]), int(match[6]))
                    != (root_k, tile_k, top_entry_k)
                    or configurations[index - 1][0] != name
                ):
                    continue
                recovered[key] = {
                    "variant": "root_tile_facts",
                    "Recall@1": float(match[9]),
                    "MRR@3": float(match[10]),
                    "weights": [1 / 3, 1 / 3, 1 / 3],
                    "normalization": normalization,
                    "experiment": "InfoPathRAG_InfoVQA_hyperparameter_sensitivity",
                    "configuration": name,
                    "weights_order": ["fact", "tile", "root"],
                    "top_k_order": [
                        "root_k",
                        "tile_k",
                        "top_entry_k",
                        "final_k",
                    ],
                    "top_k": [root_k, tile_k, top_entry_k, final_k],
                    "recovered_from_log": True,
                }

    return [
        recovered[(name, normalization)]
        for name, _, _, _ in configurations
        for normalization in normalizations
        if (name, normalization) in recovered
    ]


def _best_topk_configurations(results: list[dict]) -> dict:
    best_by_normalization = {}
    normalizations = dict.fromkeys(row["normalization"] for row in results)
    for normalization in normalizations:
        rows = [
            row for row in results
            if row["normalization"] == normalization
        ]
        if not rows:
            continue
        best_recall = max(row["Recall@1"] for row in rows)
        best_by_normalization[normalization] = {
            "best_recall_at_1": best_recall,
            "configurations": [
                {
                    "configuration": row["configuration"],
                    "top_k_order": row["top_k_order"],
                    "top_k": row["top_k"],
                    "Recall@1": row["Recall@1"],
                    "MRR@3": row["MRR@3"],
                }
                for row in rows
                if row["Recall@1"] == best_recall
            ],
        }
    return {
        "selection_metric": "Recall@1",
        "normalizations": best_by_normalization,
    }


def run_experiments(
    normalizations: tuple[str, ...] = NORMALIZATIONS,
    default_output_dir: str | None = None,
    default_mode: str = "both",
    retriever_config_path: Path | None = None,
    resume_log_path: Path | None = None,
    retriever_setup: Callable[[MyRetriever], None] | None = None,
) -> None:
    log_path = _configure_logging()
    base_args = _parser(default_output_dir, default_mode).parse_args()
    if resume_log_path is not None:
        base_args.resume_log = resume_log_path
    root_output = Path(base_args.output_dir)
    root_output.mkdir(parents=True, exist_ok=True)
    all_results: dict[str, list[dict]] = {}
    if base_args.resume and (
        base_args.mode != "topk" or base_args.single_top_k
    ):
        raise ValueError("--resume requires a full --mode topk search.")
    if base_args.single_top_k and base_args.mode != "topk":
        raise ValueError("--single-top-k requires --mode topk.")

    if base_args.mode in ("weights", "both"):
        results = []
        retriever = _make_retriever(
            base_args.root_k,
            base_args.tile_k,
            base_args.final_k,
            retriever_config_path,
        )
        if retriever_setup is not None:
            retriever_setup(retriever)
        base_results = None
        configurations = _weight_configurations()
        LOGGER.info(
            "Starting weight grid search configurations=%d step=%.1f "
            "normalizations=%s",
            len(configurations),
            1 / WEIGHT_TICKS,
            normalizations,
        )
        for index, (name, weights) in enumerate(configurations, start=1):
            for normalization in normalizations:
                LOGGER.info(
                    "Starting weight configuration=%d/%d name=%s "
                    "weights=%s normalization=%s",
                    index,
                    len(configurations),
                    name,
                    weights,
                    normalization,
                )
                summary, base_results = _run_one(
                    base_args,
                    root_output / "weights" / normalization,
                    name,
                    weights,
                    normalization,
                    base_args.root_k,
                    base_args.tile_k,
                    base_args.top_entry_k,
                    base_args.final_k,
                    retriever,
                    base_results,
                )
                results.append(summary)
                LOGGER.info(
                    "Completed weight configuration=%d/%d name=%s "
                    "normalization=%s Recall@1=%.6f MRR@3=%.6f",
                    index,
                    len(configurations),
                    name,
                    normalization,
                    summary["Recall@1"],
                    summary["MRR@3"],
                )
        _write_csv(results, root_output / "weights" / "summary.csv")
        all_results["weights"] = results
        if not base_args.skip_plots:
            _plot_results(results, root_output / "weights", "weights", normalizations)

    if base_args.mode in ("topk", "both"):
        configurations = _topk_configurations(
            (
                base_args.root_k,
                base_args.tile_k,
                base_args.top_entry_k,
            )
            if base_args.single_top_k
            else None
        )
        summary_path = root_output / "topk" / "summary.csv"
        results = (
            _resume_topk_results(
                configurations,
                normalizations,
                base_args.final_k,
                summary_path,
                base_args.resume_log or log_path,
            )
            if base_args.resume
            else []
        )
        completed_configurations = {
            (row["configuration"], row["normalization"])
            for row in results
        }
        if base_args.resume:
            LOGGER.info(
                "Resuming top-k grid search completed=%d/%d",
                len(completed_configurations),
                len(configurations) * len(normalizations),
            )
            _write_csv(results, summary_path)
        retriever = _make_retriever(
            base_args.root_k,
            base_args.tile_k,
            base_args.final_k,
            retriever_config_path,
        )
        if retriever_setup is not None:
            retriever_setup(retriever)
        LOGGER.info(
            "Starting top-k grid search configurations=%d normalizations=%s",
            len(configurations),
            normalizations,
        )
        for index, (name, root_k, tile_k, top_entry_k) in enumerate(
            configurations, start=1
        ):
            base_results = None
            for normalization in normalizations:
                if (name, normalization) in completed_configurations:
                    LOGGER.info(
                        "Skipping completed top-k configuration=%d/%d "
                        "name=%s normalization=%s",
                        index,
                        len(configurations),
                        name,
                        normalization,
                    )
                    continue
                LOGGER.info(
                    "Starting top-k configuration=%d/%d name=%s "
                    "root_k=%d tile_k=%d top_entry_k=%d final_k=%d "
                    "normalization=%s",
                    index,
                    len(configurations),
                    name,
                    root_k,
                    tile_k,
                    top_entry_k,
                    base_args.final_k,
                    normalization,
                )
                configuration_output_dir = (
                    root_output / "topk" / normalization
                )
                if base_args.single_top_k:
                    configuration_output_dir /= name
                summary, base_results = _run_one(
                    base_args,
                    configuration_output_dir,
                    name,
                    (1 / 3, 1 / 3, 1 / 3),
                    normalization,
                    root_k,
                    tile_k,
                    top_entry_k,
                    base_args.final_k,
                    retriever,
                    base_results,
                    write_detailed_artifacts=base_args.single_top_k,
                )
                results.append(summary)
                completed_configurations.add((name, normalization))
                _write_csv(results, summary_path)
                LOGGER.info(
                    "Completed top-k configuration=%d/%d name=%s "
                    "root_k=%d tile_k=%d top_entry_k=%d final_k=%d "
                    "normalization=%s "
                    "Recall@1=%.6f MRR@3=%.6f",
                    index,
                    len(configurations),
                    name,
                    root_k,
                    tile_k,
                    top_entry_k,
                    base_args.final_k,
                    normalization,
                    summary["Recall@1"],
                    summary["MRR@3"],
                )
        _write_csv(results, summary_path)
        best_results = _best_topk_configurations(results)
        best_rows = [
            {
                "normalization": normalization,
                "best_recall_at_1": scores["best_recall_at_1"],
                **configuration,
            }
            for normalization, scores in best_results["normalizations"].items()
            for configuration in scores["configurations"]
        ]
        _write_csv(best_rows, root_output / "topk" / "best_by_recall_at_1.csv")
        all_results["topk"] = results
        if not base_args.skip_plots:
            _plot_results(results, root_output / "topk", "topk", normalizations)

    if (
        base_args.mode == "both"
        and not base_args.skip_plots
        and set(all_results) == {"topk", "weights"}
    ):
        _plot_combined_results(all_results, root_output, normalizations)

    combined_results = [
        {"study": study, **result}
        for study, results in all_results.items()
        for result in results
    ]
    _write_csv(combined_results, root_output / "summary.csv")
    print(f"Sensitivity results written to {root_output}")


def main(
    normalizations: tuple[str, ...] = NORMALIZATIONS,
    default_output_dir: str | None = None,
) -> None:
    run_experiments(
        normalizations=normalizations,
        default_output_dir=default_output_dir,
    )


if __name__ == "__main__":
    main()
