#!/usr/bin/env python3
"""Grid-search path weights for the selected min6/max4 top-k configuration."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.reembed_tile_variant import _verify_embeddings
from scripts.run_topk_grid_search_minsubcomponents6_maxtiles4 import (
    _build_retriever_grid_cache,
)
from src.experiment.experiments.infopathrag_hyperparameter_sensitivity import (
    run_experiments,
)

VARIANT_DIR = (
    REPO_ROOT
    / "artifacts"
    / "InfoVQA"
    / "tile_minsubcomponents_6_max_tiles_4_estimated_full_batch"
)
OUTPUT_DIR = (
    REPO_ROOT
    / "algorithm_results"
    / "InfoPathRAG"
    / "InfoVQA"
    / "weight_grid_search_min6_max4_r2_t512_e512_raw"
)


def main() -> None:
    serialization_dir = VARIANT_DIR / "serializations"
    embedding_dir = VARIANT_DIR / "embedding_retest" / "MM-Embed"
    _verify_embeddings(embedding_dir, serialization_dir)
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists; refusing to overwrite: {OUTPUT_DIR}"
        )

    variant_config_path = VARIANT_DIR / "retriever_config.yaml"
    config = yaml.safe_load(variant_config_path.read_text(encoding="utf-8"))
    config["embedding_dir"] = str(embedding_dir)
    config["tile_manifest"] = str(
        VARIANT_DIR / "tiles_after_process" / "manifest.json"
    )
    config["tile_facts_dir"] = str(VARIANT_DIR / "facts_each_tile")
    config["force_overwrite"] = False

    with tempfile.TemporaryDirectory(
        prefix="infopathrag-weights-min6-max4-r2-t512-e512-"
    ) as temp_dir:
        config_path = Path(temp_dir) / "retriever_config.yaml"
        config_path.write_text(
            yaml.safe_dump(config, sort_keys=False),
            encoding="utf-8",
        )
        sys.argv = [
            sys.argv[0],
            "--mode",
            "weights",
            "--root-k",
            "2",
            "--tile-k",
            "512",
            "--top-entry-k",
            "512",
            "--final-k",
            "30",
            "--output-dir",
            str(OUTPUT_DIR),
            "--skip-plots",
        ]
        run_experiments(
            normalizations=("raw",),
            default_output_dir=str(OUTPUT_DIR),
            default_mode="weights",
            retriever_config_path=config_path,
            retriever_setup=_build_retriever_grid_cache,
        )


if __name__ == "__main__":
    main()
