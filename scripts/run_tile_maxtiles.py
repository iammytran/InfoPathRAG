#!/usr/bin/env python3
"""Run the tile pipeline for max_tiles=2, 4, 6, 8, and 10 by default.

Each run keeps min_subcomponents=6, uses estimated component counts from
debug/estimated_components.json, and has isolated artifacts, cache, logs, and
retrieval output. The existing runner performs tiling, Qwen processing,
embedding, and retrieval, resuming completed work when rerun. Retrieval uses
equal path weights and top-k values (2, 2, 4).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = Path(__file__).with_name("run_tile_minsubcomponents.py")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-tiles",
        type=int,
        nargs="+",
        default=[2, 4, 6, 8, 10],
        help="Tile caps to compare (default: 2 4 6 8 10).",
    )
    parser.add_argument(
        "--min-subcomponents",
        type=int,
        default=6,
        help="Fixed component-density target for each run (default: 6).",
    )
    parser.add_argument(
        "--run-tag",
        default="estimated_full_batch",
        help=(
            "Suffix for isolated artifact and retrieval folders "
            "(default: estimated_full_batch)."
        ),
    )
    parser.add_argument(
        "--estimated-components",
        type=Path,
        default=REPO_ROOT / "debug" / "estimated_components.json",
        help="Estimated component counts (default: debug/estimated_components.json).",
    )
    parser.add_argument("--overlap", type=int, default=0)
    parser.add_argument("--num-gpus", type=int, default=8)
    parser.add_argument("--generate-image-summaries", action="store_true")
    parser.add_argument("--generate-tile-summaries", action="store_true")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only artifacts for the selected max_tiles variants.",
    )
    args = parser.parse_args(argv)

    if not args.max_tiles or any(value < 1 for value in args.max_tiles):
        parser.error("--max-tiles values must be positive integers.")
    if len(set(args.max_tiles)) != len(args.max_tiles):
        parser.error("--max-tiles values must be unique.")
    if args.min_subcomponents < 1:
        parser.error("--min-subcomponents must be a positive integer.")
    if args.num_gpus < 1:
        parser.error("--num-gpus must be at least 1.")
    if args.overlap < 0:
        parser.error("--overlap must be non-negative.")
    if args.run_tag is not None and (
        args.run_tag in {".", ".."} or Path(args.run_tag).name != args.run_tag
    ):
        parser.error("--run-tag must be a single path component.")

    for max_tiles in args.max_tiles:
        variant_name = (
            f"tile_minsubcomponents_{args.min_subcomponents}_max_tiles_{max_tiles}"
        )
        if args.run_tag:
            variant_name = f"{variant_name}_{args.run_tag}"
        command = [
            sys.executable,
            str(RUNNER_PATH),
            "--min-subcomponents",
            str(args.min_subcomponents),
            "--max-tiles",
            str(max_tiles),
            "--overlap",
            str(args.overlap),
            "--num-gpus",
            str(args.num_gpus),
            "--variant-name",
            variant_name,
            "--retrieval-suffix",
            "weights_1-1-1",
            "--retrieval-weights",
            str(1 / 3),
            str(1 / 3),
            str(1 / 3),
        ]
        command.extend(
            [
                "--estimated-components",
                str(args.estimated_components.resolve()),
            ]
        )
        if args.generate_image_summaries:
            command.append("--generate-image-summaries")
        if args.generate_tile_summaries:
            command.append("--generate-tile-summaries")
        if args.overwrite:
            command.append("--overwrite")

        print(
            f"==> Starting max_tiles={max_tiles}, "
            f"min_subcomponents={args.min_subcomponents}",
            flush=True,
        )
        subprocess.run(command, cwd=REPO_ROOT, check=True)


if __name__ == "__main__":
    main()
