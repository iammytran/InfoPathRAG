#!/usr/bin/env python3
"""Plot InfoPathRAG InfoVQA path-weight sensitivity."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


DEFAULT_RESULTS_DIR = Path(
    "/workspace/InfoPathRAG/algorithm_results/InfoPathRAG/InfoVQA/retrieval"
)
DEFAULT_OUTPUT_PREFIX = DEFAULT_RESULTS_DIR / "weight_sensitivity"


@dataclass(frozen=True)
class WeightResult:
    weights: tuple[float, float, float]
    label: str
    recall_at_1: float
    mrr_at_3: float
    summary_path: Path


# Folder suffixes encode weights as percentages without decimal points.
CONFIGURATIONS = (
    ((1 / 3, 1 / 3, 1 / 3), "1/3, 1/3, 1/3", "50-50-50-50-heavy-facts-equal"),
    ((0.4, 0.3, 0.3), "0.4, 0.3, 0.3", "50-50-50-heavy-facts-433"),
    ((0.4, 0.4, 0.2), "0.4, 0.4, 0.2", "50-50-50-heavy-facts-442"),
    ((0.5, 0.3, 0.2), "0.5, 0.3, 0.2", "50-50-50-heavy-facts-532"),
    ((0.6, 0.2, 0.2), "0.6, 0.2, 0.2", "50-50-50-heavy-facts-622"),
    ((0.6, 0.3, 0.1), "0.6, 0.3, 0.1", "50-50-50-heavy-facts-631"),
    ((0.8, 0.1, 0.1), "0.8, 0.1, 0.1", "50-50-50-heavy-facts-811"),
)


def load_results(results_dir: Path) -> list[WeightResult]:
    """Load and validate all requested weight summaries."""
    results = []
    for weights, label, suffix in CONFIGURATIONS:
        summary_path = (
            results_dir / f"root-tile-full-path-{suffix}" / "retrieval_summary.json"
        )
        if not summary_path.is_file():
            raise FileNotFoundError(f"Missing requested summary: {summary_path}")
        with summary_path.open(encoding="utf-8") as handle:
            summary = json.load(handle)
        results.append(
            WeightResult(
                weights=weights,
                label=label,
                recall_at_1=float(summary["recall@1"]),
                mrr_at_3=float(summary["mrr@3"]),
                summary_path=summary_path,
            )
        )
    return results


def plot_results(results: list[WeightResult], output_prefix: Path) -> tuple[Path, Path]:
    """Create and save a publication-quality weight-sensitivity plot."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "legend.fontsize": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    x = list(range(len(results)))
    recall = [result.recall_at_1 for result in results]
    mrr = [result.mrr_at_3 for result in results]
    labels = [result.label for result in results]

    figure, axis = plt.subplots(figsize=(11, 6.2), constrained_layout=True)
    recall_line = axis.plot(
        x,
        recall,
        color="#0072B2",
        marker="o",
        markersize=7,
        linewidth=2.3,
        label="Recall@1",
    )[0]
    mrr_line = axis.plot(
        x,
        mrr,
        color="#D55E00",
        marker="s",
        markersize=7,
        linewidth=2.3,
        label="MRR@3",
    )[0]

    for index, result in enumerate(results):
        axis.annotate(
            f"{result.recall_at_1:.3f}",
            (index, result.recall_at_1),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            color="#0072B2",
        )
        axis.annotate(
            f"{result.mrr_at_3:.3f}",
            (index, result.mrr_at_3),
            xytext=(0, -17),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            color="#D55E00",
        )

    axis.set_xticks(x)
    axis.set_xticklabels(labels)
    axis.set_xlabel(r"Path weights $(\alpha, \beta, \gamma)$")
    axis.set_ylabel("Recall@1 / MRR@3")
    axis.set_title("InfoPathRAG InfoVQA Weight Sensitivity")
    axis.set_ylim(0.7, 0.9)
    axis.yaxis.set_major_formatter(PercentFormatter(1.0))
    axis.grid(axis="y", color="#D9D9D9", linewidth=0.8, alpha=0.8)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(handles=[recall_line, mrr_line], loc="best", frameon=True)

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = output_prefix.with_suffix(".pdf")
    png_path = output_prefix.with_suffix(".png")
    figure.savefig(pdf_path, bbox_inches="tight")
    figure.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return pdf_path, png_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--output-prefix", type=Path, default=DEFAULT_OUTPUT_PREFIX
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = load_results(args.results_dir)
    pdf_path, png_path = plot_results(results, args.output_prefix)
    for result in results:
        print(
            f"weights=({result.label}) "
            f"Recall@1={result.recall_at_1:.4f} "
            f"MRR@3={result.mrr_at_3:.4f}"
        )
    print(f"Saved PDF: {pdf_path}")
    print(f"Saved PNG: {png_path}")


if __name__ == "__main__":
    main()
