#!/usr/bin/env python3
"""Grid-search InfoPathRAG top-k settings on the re-embedded min6/max4 corpus."""
from __future__ import annotations

import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.experiment.experiments.infopathrag_hyperparameter_sensitivity import (
    run_experiments,
)
from scripts.reembed_tile_variant import _verify_embeddings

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
    / "topk_grid_search_min6_max4_reembedded_raw"
)


def _batched_cosine_scores(
    queries: torch.Tensor,
    embeddings: torch.Tensor,
    gpu_ids: list[int],
) -> torch.Tensor:
    queries = queries.detach().cpu().float().contiguous()
    embeddings = embeddings.detach().cpu().float().contiguous()
    scores = torch.empty((queries.shape[0], embeddings.shape[0]), dtype=torch.float32)
    boundaries = [
        (len(queries) * index // len(gpu_ids), len(queries) * (index + 1) // len(gpu_ids))
        for index in range(len(gpu_ids))
    ]

    def score_chunk(gpu_id: int, start: int, end: int):
        device = torch.device(f"cuda:{gpu_id}")
        with torch.no_grad(), torch.cuda.device(device):
            query_batch = F.normalize(
                queries[start:end].to(device), p=2, dim=1, eps=1e-8
            )
            normalized_embeddings = F.normalize(
                embeddings.to(device), p=2, dim=1, eps=1e-8
            )
            chunk_scores = query_batch @ normalized_embeddings.T
            return start, chunk_scores.cpu()

    with ThreadPoolExecutor(max_workers=len(gpu_ids)) as executor:
        futures = [
            executor.submit(score_chunk, gpu_id, start, end)
            for gpu_id, (start, end) in zip(gpu_ids, boundaries)
            if start < end
        ]
        for future in futures:
            start, chunk_scores = future.result()
            scores[start : start + len(chunk_scores)] = chunk_scores
    return scores


def _build_retriever_grid_cache(retriever) -> None:
    raw_gpu_ids = os.environ.get("INFOPATHRAG_FAISS_GPUS")
    if not raw_gpu_ids:
        raise RuntimeError(
            "Set INFOPATHRAG_FAISS_GPUS to all eight visible GPU ids."
        )
    try:
        gpu_ids = [int(value.strip()) for value in raw_gpu_ids.split(",")]
    except ValueError as exc:
        raise ValueError(
            "INFOPATHRAG_FAISS_GPUS must be comma-separated integers."
        ) from exc
    if len(gpu_ids) != 8 or len(set(gpu_ids)) != 8:
        raise ValueError("The grid search requires eight unique FAISS GPU ids.")
    if torch.cuda.device_count() < 8 or any(
        gpu_id < 0 or gpu_id >= torch.cuda.device_count() for gpu_id in gpu_ids
    ):
        raise RuntimeError("All eight requested GPUs must be visible to PyTorch.")

    qids = [
        str(qid) for qid in retriever._questions_manager.get_qid_list()
    ]
    queries = torch.stack(
        [
            retriever._questions_manager
            .get_question_instance_by_qid(qid)
            .get_embedding()
            for qid in qids
        ]
    ).float()
    qid_to_index = {qid: index for index, qid in enumerate(qids)}
    selections = {}

    for level in ("root", "tile"):
        indexer = retriever.info_level_to_indexer[level]
        top_k = min(512, indexer._faiss_index.ntotal)
        distances, indices = indexer._faiss_index.search(
            queries.detach().cpu().numpy(), top_k
        )
        for query_index, qid in enumerate(qids):
            selected = []
            for distance, vector_index in zip(
                distances[query_index], indices[query_index]
            ):
                if vector_index < 0:
                    continue
                target = indexer._idx2target[str(int(vector_index))]
                normalized_target = retriever._target_parts(target)
                is_valid = (
                    retriever._is_infographic_target(target)
                    if level == "root"
                    else retriever._is_tile_target(target)
                )
                if is_valid:
                    selected.append((normalized_target, float(distance)))
            selections.setdefault(qid, {})[level] = selected

    score_matrices = {}
    for level in ("root", "tile", "fact"):
        indexer = retriever.info_level_to_indexer[level]
        print(
            f"==> Precomputing {level} cosine scores for {len(qids)} queries "
            f"across {len(gpu_ids)} GPUs",
            flush=True,
        )
        score_matrices[id(indexer)] = _batched_cosine_scores(
            queries,
            indexer.get_embeddings(),
            gpu_ids,
        )

    retriever._infovqa_grid_score_cache = {
        "qid_to_index": qid_to_index,
        "selections": selections,
        "score_matrices": score_matrices,
    }
    print("==> GPU score and top-k caches ready.", flush=True)


def main() -> None:
    serialization_dir = VARIANT_DIR / "serializations"
    embedding_dir = VARIANT_DIR / "embedding_retest" / "MM-Embed"
    required_paths = [
        embedding_dir / f"{name}.{extension}"
        for name in ("image", "subimage", "tile_fact")
        for extension in ("pt", "json")
    ]
    required_paths.extend(
        [
            VARIANT_DIR / "tiles_after_process" / "manifest.json",
            VARIANT_DIR / "facts_each_tile",
            serialization_dir / "image.json",
        ]
    )
    missing = [path for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing min6/max4 grid-search artifacts: "
            + ", ".join(str(path) for path in missing)
        )
    if OUTPUT_DIR.exists() and "--resume" not in sys.argv:
        raise FileExistsError(
            f"Output directory already exists; use --resume to continue safely: {OUTPUT_DIR}"
        )
    _verify_embeddings(embedding_dir, serialization_dir)

    variant_config_path = VARIANT_DIR / "retriever_config.yaml"
    config = yaml.safe_load(variant_config_path.read_text(encoding="utf-8"))
    config["embedding_dir"] = str(
        VARIANT_DIR / "embedding_retest" / "MM-Embed"
    )
    config["tile_manifest"] = str(
        VARIANT_DIR / "tiles_after_process" / "manifest.json"
    )
    config["tile_facts_dir"] = str(VARIANT_DIR / "facts_each_tile")
    config["force_overwrite"] = False

    with tempfile.TemporaryDirectory(prefix="infopathrag-topk-min6-max4-") as temp_dir:
        config_path = Path(temp_dir) / "retriever_config.yaml"
        config_path.write_text(
            yaml.safe_dump(config, sort_keys=False),
            encoding="utf-8",
        )
        run_experiments(
            normalizations=("raw",),
            default_output_dir=str(OUTPUT_DIR),
            default_mode="topk",
            retriever_config_path=config_path,
            resume_log_path=OUTPUT_DIR / "topk" / "grid-search.log",
            retriever_setup=_build_retriever_grid_cache,
        )


if __name__ == "__main__":
    main()
