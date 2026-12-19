#!/usr/bin/env python3
"""Re-embed a tile variant into a separate directory and verify the vectors."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.lilac.lcg_constructor.tile_infographics import embed_serializations

DEFAULT_VARIANT_DIR = (
    REPO_ROOT
    / "artifacts"
    / "InfoVQA"
    / "tile_minsubcomponents_6_max_tiles_2_estimated_full_batch"
)
CORPORA = {
    "image": "image.json",
    "subimage": "subimage.json",
    "tile_fact": "tile_fact.json",
}


def _verify_embeddings(
    embedding_dir: Path, serialization_dir: Path
) -> None:
    for name, serialization_name in CORPORA.items():
        embeddings_path = embedding_dir / f"{name}.pt"
        index_path = embedding_dir / f"{name}.json"
        serialization_path = serialization_dir / serialization_name
        expected_count = len(
            json.loads(serialization_path.read_text(encoding="utf-8"))
        )
        embeddings = torch.load(
            embeddings_path, map_location="cpu", weights_only=True
        ).float()
        index = json.loads(index_path.read_text(encoding="utf-8"))

        if embeddings.ndim != 2 or embeddings.shape[1] != 4096:
            raise ValueError(
                f"{name}: expected an N x 4096 tensor, got {tuple(embeddings.shape)}"
            )
        if embeddings.shape[0] != expected_count or len(index) != expected_count:
            raise ValueError(
                f"{name}: expected {expected_count} rows, got "
                f"{embeddings.shape[0]} vectors and {len(index)} index entries"
            )
        if not torch.isfinite(embeddings).all():
            raise ValueError(f"{name}: embeddings contain non-finite values")

        norms = torch.linalg.vector_norm(embeddings, dim=1)
        zero_count = int((norms == 0).sum())
        if zero_count:
            raise ValueError(f"{name}: found {zero_count} zero vectors")

        print(
            f"{name}: {len(index)} vectors, dimension={embeddings.shape[1]}, "
            f"norm_min={norms.min().item():.6f}, "
            f"norm_max={norms.max().item():.6f}"
        )


def _validate_output_dir(embedding_dir: Path) -> None:
    if embedding_dir.is_symlink():
        raise ValueError(f"Refusing to use symlink output directory: {embedding_dir}")
    if embedding_dir.exists() and (
        not embedding_dir.is_dir() or any(embedding_dir.iterdir())
    ):
        raise ValueError(
            f"Refusing to reuse or overwrite non-empty output directory: {embedding_dir}"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant-dir",
        type=Path,
        default=DEFAULT_VARIANT_DIR,
        help=f"Variant containing serialized inputs (default: {DEFAULT_VARIANT_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output parent directory; a fresh MM-Embed folder is created inside it.",
    )
    parser.add_argument("--num-gpus", type=int, default=8)
    args = parser.parse_args(argv)

    if args.num_gpus < 1:
        parser.error("--num-gpus must be at least 1.")

    variant_dir = args.variant_dir.resolve()
    serialization_dir = variant_dir / "serializations"
    input_paths = [
        serialization_dir / filename for filename in CORPORA.values()
    ]
    missing = [path for path in input_paths if not path.is_file()]
    if missing:
        parser.error(
            "Missing serialized embedding inputs: "
            + ", ".join(str(path) for path in missing)
        )

    output_parent = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else variant_dir / "embedding_retest"
    )
    embedding_dir = output_parent / "MM-Embed"
    try:
        _validate_output_dir(embedding_dir)
    except ValueError as exc:
        parser.error(str(exc))

    print(f"Variant: {variant_dir}", flush=True)
    print(f"Output: {embedding_dir}", flush=True)
    embed_serializations(
        serialization_dir / "image.json",
        serialization_dir / "subimage.json",
        serialization_dir / "tile_fact.json",
        output_parent,
        args.num_gpus,
    )
    _verify_embeddings(embedding_dir, serialization_dir)
    print("All re-embedded corpora passed validation.", flush=True)


if __name__ == "__main__":
    main()
