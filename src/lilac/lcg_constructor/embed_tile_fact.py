"""Re-embed the InfoVQA tile-fact corpus using MM-Embed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.models.embedder.mmembed import MMEmbed
from src.models.embedder.sharded_runner import encode_one_corpus
from src.utils.utils import REPO_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-gpus", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--suffix", default="new")
    args = parser.parse_args()

    base = Path(REPO_ROOT) / "artifacts/InfoVQA/embeddings"
    corpus_path = base / "serializations/tile_fact.json"
    output_dir = base / "MM-Embed"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_pt = output_dir / f"tile_fact_{args.suffix}.pt"
    output_index = output_dir / f"tile_fact_{args.suffix}.json"

    if output_pt.exists() or output_index.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {output_pt} or {output_index}"
        )

    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    corpus_ids = [row["id"] for row in corpus]
    if len({json.dumps(item, sort_keys=True) for item in corpus_ids}) != len(corpus_ids):
        raise ValueError(f"Duplicate target IDs in {corpus_path}")

    encode_one_corpus(
        embedder_cls=MMEmbed,
        tmp_prefix="tile_fact_rebuild_",
        corpus_in_filepath=str(corpus_path),
        out_embeddings_path=str(output_pt),
        out_index_path=str(output_index),
        num_gpus=args.num_gpus,
        max_length=4096,
        batch_size=args.batch_size,
    )

    index = json.loads(output_index.read_text(encoding="utf-8"))
    indexed_ids = [index[str(i)] for i in range(len(index))]
    embeddings = torch.load(output_pt, map_location="cpu")
    if indexed_ids != corpus_ids or embeddings.shape[0] != len(corpus):
        raise RuntimeError(
            "Re-embedded tile_fact artifacts do not match the serialized corpus: "
            f"corpus={len(corpus)}, index={len(index)}, vectors={embeddings.shape[0]}"
        )

    print(
        f"Verified {len(index)} tile_fact vectors and index entries. "
        f"Files: {output_pt}, {output_index}"
    )


if __name__ == "__main__":
    main()
