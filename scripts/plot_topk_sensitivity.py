#!/usr/bin/env python3
"""Plot InfoPathRAG InfoVQA top-k sensitivity results.

The script discovers directories named ``root-tile-full-path-X-X-X`` and
reads their ``retrieval_summary.json`` files. Only configurations where all
three top-k values are equal are plotted, for example ``50-50-50``.
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


DEFAULT_RESULTS_DIR = Path(
    "/workspace/InfoPathRAG/algorithm_results/InfoPathRAG/InfoVQA/retrieval"
)
DEFAULT_OUTPUT_PREFIX = DEFAULT_RESULTS_DIR / "topk_sensitivity"
CONFIG_PATTERN = re.compile(r"^root-tile-full-path-(\d+)-(\d+)-(\d+)$")


@dataclass(frozen=True)
class Result:
    top_k: int
    recall_at_1: float
    mrr_at_3: float
    latency_seconds: float
    summary_path: Path


def load_results(results_dir: Path, top_k_values: range) -> list[Result]:
    """Load equal root/tile/final top-k summaries in ascending top-k order."""
    wanted = set(top_k_values)
    results: list[Result] = []

    for directory in sorted(results_dir.iterdir()):
        if not directory.is_dir():
            continue
        match = CONFIG_PATTERN.fullmatch(directory.name)
        if not match:
            continue
        values = tuple(int(value) for value in match.groups())
        if len(set(values)) != 1 or values[0] not in wanted:
            continue

        summary_path = directory / "retrieval_summary.json"
        if not summary_path.is_file():
            warnings.warn(f"Skipping missing summary: {summary_path}")
            continue
        with summary_path.open(encoding="utf-8") as handle:
            summary = json.load(handle)

        num_questions = int(summary["num_questions"])
        if num_questions <= 0:
            raise ValueError(f"num_questions must be positive: {summary_path}")
        results.append(
            Result(
                top_k=values[0],
                recall_at_1=float(summary["recall@1"]),
                mrr_at_3=float(summary["mrr@3"]),
                latency_seconds=float(summary["total_time_seconds"])
                / num_questions,
                summary_path=summary_path,
            )
        )

    results.sort(key=lambda result: result.top_k)
    found = {result.top_k for result in results}
    missing = sorted(wanted - found)
    if missing:
        warnings.warn(
            "No equal root/tile/final summary found for top-k values: "
            + ", ".join(str(value) for value in missing)
        )
    if not results:
        raise FileNotFoundError(
            f"No matching retrieval summaries found under {results_dir}"
        )
    return results


def plot_results(
    results: list[Result],
    output_prefix: Path,
    latency_threshold: float,
) -> tuple[Path, Path]:
    """Create and save a publication-quality sensitivity plot."""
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

    x = [result.top_k for result in results]
    recall = [result.recall_at_1 for result in results]
    mrr = [result.mrr_at_3 for result in results]
    latency = [result.latency_seconds for result in results]
    under_threshold = [value < latency_threshold for value in latency]

    fig, axis = plt.subplots(figsize=(10.5, 6.2), constrained_layout=True)
    latency_axis = axis.twinx()

    recall_line = axis.plot(
        x,
        recall,
        color="#0072B2",
        marker="o",
        markersize=6,
        linewidth=2.2,
        label="Recall@1",
        zorder=3,
    )[0]
    mrr_line = axis.plot(
        x,
        mrr,
        color="#D55E00",
        marker="s",
        markersize=6,
        linewidth=2.2,
        label="MRR@3",
        zorder=3,
    )[0]
    latency_line = latency_axis.plot(
        x,
        latency,
        color="#333333",
        marker="D",
        markersize=5,
        linestyle=(0, (5, 2)),
        linewidth=1.6,
        label="Mean latency",
        zorder=2,
    )[0]
    latency_axis.axhline(
        latency_threshold,
        color="#555555",
        linestyle=":",
        linewidth=1.7,
        label=f"Strict threshold ({latency_threshold:.1f} s)",
        zorder=1,
    )

    for top_k, value, is_fast in zip(x, latency, under_threshold):
        latency_axis.annotate(
            f"{value:.3f}s",
            (top_k, value),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#333333",
        )
        if not is_fast:
            latency_axis.scatter(
                top_k,
                value,
                s=70,
                facecolors="none",
                edgecolors="#C00000",
                linewidths=1.5,
                zorder=4,
            )

    axis.set_xlabel("Equal top-k configuration (root = tile = entries)")
    axis.set_ylabel("Recall@1 / MRR@3")
    latency_axis.set_ylabel("Mean retrieval latency (seconds/query)")
    axis.yaxis.set_major_formatter(PercentFormatter(1.0))
    axis.set_xticks(x)
    axis.set_xlim(min(x) - 3, max(x) + 3)
    axis.set_ylim(0.7, 0.9)
    latency_axis.set_ylim(0, max(max(latency) * 1.28, latency_threshold * 1.35))
    axis.set_title("InfoPathRAG InfoVQA TopK Sensitivity")
    axis.grid(axis="y", color="#D9D9D9", linewidth=0.8, alpha=0.8)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    latency_axis.spines["top"].set_visible(False)

    legend_handles = [
        recall_line,
        mrr_line,
        latency_line,
        Line2D(
            [0],
            [0],
            color="#555555",
            linestyle=":",
            linewidth=1.7,
            label=f"Strict threshold ({latency_threshold:.1f} s)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="none",
            markeredgecolor="#C00000",
            label="Over threshold",
        ),
    ]
    axis.legend(handles=legend_handles, loc="upper left", frameon=True)

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = output_prefix.with_suffix(".pdf")
    png_path = output_prefix.with_suffix(".png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory containing root-tile-full-path-X-X-X results.",
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=DEFAULT_OUTPUT_PREFIX,
        help="Output path without extension; .pdf and .png are appended.",
    )
    parser.add_argument(
        "--min-top-k",
        type=int,
        default=10,
        help="Smallest equal top-k value to include.",
    )
    parser.add_argument(
        "--max-top-k",
        type=int,
        default=100,
        help="Largest equal top-k value to include.",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=10,
        help="Step between equal top-k values.",
    )
    parser.add_argument(
        "--latency-threshold",
        type=float,
        default=0.1,
        help="Strict per-query latency threshold in seconds.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.min_top_k > args.max_top_k or args.step <= 0:
        raise ValueError("Require min-top-k <= max-top-k and step > 0")
    if args.latency_threshold <= 0:
        raise ValueError("latency-threshold must be positive")

    top_k_values = range(args.min_top_k, args.max_top_k + 1, args.step)
    results = load_results(args.results_dir, top_k_values)
    pdf_path, png_path = plot_results(
        results, args.output_prefix, args.latency_threshold
    )

    print(f"Loaded {len(results)} configurations:")
    for result in results:
        status = "under" if result.latency_seconds < args.latency_threshold else "over"
        print(
            f"  top_k={result.top_k:3d} "
            f"Recall@1={result.recall_at_1:.4f} "
            f"MRR@3={result.mrr_at_3:.4f} "
            f"latency={result.latency_seconds:.4f}s ({status} threshold)"
        )
    print(f"Saved PDF: {pdf_path}")
    print(f"Saved PNG: {png_path}")


if __name__ == "__main__":
    main()
