#!/usr/bin/env python3
"""Build isolated InfoVQA tile/embed indexes and run InfoPathRAG per tile density.

Run with Conda available and all eight GPUs visible:
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 scripts/run_tile_minsubcomponents.py

The default variants are 2, 1, and 8; the existing value 4 is not rerun.
Completed tile/Qwen/embed outputs are resumed automatically, and the invariant
root-image embedding is reused from the existing case-4 artifacts.
Stages run in lilac-qwen, lilac-mmembed, and lilac-baseline-faissgpu respectively.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CACHE_VERSION = 1
RETRIEVAL_WEIGHTS = [0.5, 0.5, 0.0]
RETRIEVAL_TOP_K = {"root_k": 2, "tile_k": 2, "top_entry_k": 4}
DEFAULT_INPUT = REPO_ROOT / "datasets" / "InfoVQA" / "image_components" / "test"
DEFAULT_ESTIMATES = REPO_ROOT / "debug" / "estimated_components.json"
VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
ENVIRONMENTS = {
    "qwen": "lilac-qwen",
    "embed": "lilac-mmembed",
    "retrieve": "lilac-baseline-faissgpu",
}
LOCAL_MODEL_DIRS = {
    "qwen": REPO_ROOT / "models" / "Qwen2.5-VL-7B-Instruct",
    "embed": REPO_ROOT / "models" / "MM-Embed",
}


def _configure_faiss_gpus(num_gpus: int) -> None:
    if "INFOPATHRAG_FAISS_GPU" in os.environ or "INFOPATHRAG_FAISS_GPUS" in os.environ:
        return
    if num_gpus == 1:
        os.environ["INFOPATHRAG_FAISS_GPU"] = "0"
    else:
        os.environ["INFOPATHRAG_FAISS_GPUS"] = ",".join(
            str(gpu_id) for gpu_id in range(num_gpus)
        )


def _copy_image_summaries(source_dir: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    if source_dir.is_dir():
        for source in source_dir.glob("*.txt"):
            target = target_dir / source.name
            if not target.exists():
                shutil.copy2(source, target)


def _file_signature(path: Path) -> dict[str, int | str]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _cache_spec(args: argparse.Namespace, artifacts_dir: Path, min_subcomponents: int) -> dict:
    image_paths = sorted(
        path
        for path in DEFAULT_INPUT.iterdir()
        if path.is_file() and path.suffix.lower() in VALID_IMAGE_EXTS
    )
    return {
        "version": CACHE_VERSION,
        "min_subcomponents": min_subcomponents,
        "max_tiles": args.max_tiles,
        "overlap": args.overlap,
        "estimated_components": _file_signature(args.estimated_components),
        "images": [_file_signature(path) for path in image_paths],
        "image_summaries": [
            _file_signature(path)
            for path in sorted(
                (artifacts_dir / "image_summaries" / "test").glob("*.txt")
            )
        ],
        "generate_image_summaries": args.generate_image_summaries,
        "generate_tile_summaries": args.generate_tile_summaries,
        "retrieval": {
            **RETRIEVAL_TOP_K,
            "path_weights": getattr(
                args, "retrieval_weights", RETRIEVAL_WEIGHTS
            ),
        },
    }


def _load_or_create_cache(cache_path: Path, spec: dict, overwrite: bool) -> dict:
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("spec") != spec:
            if not overwrite:
                old_spec = cached.get("spec", {})
                old_non_retrieval = {
                    key: value for key, value in old_spec.items()
                    if key != "retrieval"
                }
                new_non_retrieval = {
                    key: value for key, value in spec.items()
                    if key != "retrieval"
                }
                if (
                    old_non_retrieval != new_non_retrieval
                    or not isinstance(old_spec.get("retrieval"), dict)
                ):
                    raise RuntimeError(
                        f"Cached inputs/config differ at {cache_path}; "
                        "pass --overwrite to rebuild this variant."
                    )
                cached["spec"] = spec
                cached["retrieval_complete"] = False
                return cached
            return {"spec": spec, "retrieval_complete": False}
        return cached
    if cache_path.parent.exists() and any(cache_path.parent.iterdir()) and not overwrite:
        raise RuntimeError(
            f"Found artifacts without a cache manifest in {cache_path.parent}; "
            "pass --overwrite to rebuild this variant."
        )
    return {"spec": spec, "retrieval_complete": False}


def _write_cache(cache_path: Path, cache: dict) -> None:
    temporary_path = cache_path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(cache, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary_path.replace(cache_path)


def _record_step(
    variant_dir: Path,
    step: str,
    status: str,
    artifacts: list[Path],
    error: str | None = None,
) -> None:
    cache_path = variant_dir / "run_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    step_record = {
        "status": status,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "artifacts": [str(path) for path in artifacts],
    }
    if error is not None:
        step_record["error"] = error
    cache.setdefault("steps", {})[step] = step_record
    _write_cache(cache_path, cache)


def _run_tracked_step(
    variant_dir: Path,
    step: str,
    artifacts: list[Path],
    operation: Callable[[], Any],
    *,
    reused: bool = False,
) -> Any:
    _record_step(variant_dir, step, "running", artifacts)
    try:
        result = operation()
    except Exception as exc:
        _record_step(variant_dir, step, "failed", artifacts, str(exc))
        raise
    _record_step(
        variant_dir,
        step,
        "reused" if reused else "completed",
        artifacts,
    )
    return result


def _load_valid_manifest(path: Path, require_boundaries: bool = False) -> dict | None:
    if not path.is_file():
        return None
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if not isinstance(manifest, dict):
        return None
    infographics = manifest.get("infographics")
    if not isinstance(infographics, list) or not infographics:
        return None
    for info in infographics:
        original_path = Path(info["original"]["path"])
        if not original_path.is_file():
            return None
        tiles = info.get("tiles")
        if not isinstance(tiles, list) or not tiles:
            return None
        for tile in tiles:
            if not Path(tile["path"]).is_file():
                return None
            if require_boundaries and not isinstance(tile.get("boundary"), dict):
                return None
    return manifest


def _boundaries_are_cached(manifest: dict, process_dir: Path) -> bool:
    return all(
        (process_dir / f"{Path(tile['filename']).stem}.json").is_file()
        and (process_dir / f"{Path(tile['filename']).stem}.json").stat().st_size > 0
        for info in manifest["infographics"]
        for tile in info["tiles"]
    )


def _reuse_case4_root_assets(
    artifacts_dir: Path,
    manifest: dict,
    top_path: Path,
    embedding_dir: Path,
) -> bool:
    source_serialization = artifacts_dir / "embeddings" / "serializations" / "image.json"
    source_embeddings = artifacts_dir / "embeddings" / "MM-Embed"
    source_embedding = source_embeddings / "image.pt"
    source_index = source_embeddings / "image.json"
    if not all(
        path.is_file() and path.stat().st_size > 0
        for path in (source_serialization, source_embedding, source_index)
    ):
        return False

    expected_images = {
        (Path(info["original"]["filename"]).name, "i_1"): str(
            Path(info["original"]["path"]).resolve()
        )
        for info in manifest["infographics"]
    }
    cached_serializations = json.loads(source_serialization.read_text(encoding="utf-8"))
    cached_images = {
        tuple(row["id"]): str(Path(row["target"]["images"][0]).resolve())
        for row in cached_serializations
    }
    cached_index = json.loads(source_index.read_text(encoding="utf-8"))
    indexed_ids = {tuple(target) for target in cached_index.values()}
    if (
        len(cached_serializations) != len(expected_images)
        or len(cached_index) != len(expected_images)
        or cached_images != expected_images
        or indexed_ids != set(expected_images)
    ):
        return False

    embedding_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_serialization, top_path)
    shutil.copy2(source_embedding, embedding_dir / "image.pt")
    shutil.copy2(source_index, embedding_dir / "image.json")
    print("[cache] Reusing case-4 root image serialization and embedding.", flush=True)
    return True


def _retrieval_output_is_complete(
    retrieval_dir: Path,
    run_name: str,
    retrieval_weights: list[float],
) -> bool:
    result_path = retrieval_dir / f"{run_name}.jsonl"
    config_path = retrieval_dir / "run_config.yaml"
    if not result_path.is_file() or not config_path.is_file():
        return False

    questions_path = REPO_ROOT / "datasets" / "InfoVQA" / "QAs_test.json"
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    expected_qids = {str(item["qid"]) for item in questions}
    try:
        results = [
            json.loads(line)
            for line in result_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except json.JSONDecodeError:
        return False
    result_qids = [str(item.get("qid")) for item in results]
    if len(result_qids) != len(expected_qids) or set(result_qids) != expected_qids:
        return False

    from src.utils.utils import read_yaml

    saved_config = read_yaml(str(config_path))
    saved_params = saved_config.get("parameters", {})
    return (
        saved_config.get("run_name") == run_name
        and saved_params.get("root_k") == RETRIEVAL_TOP_K["root_k"]
        and saved_params.get("tile_k") == RETRIEVAL_TOP_K["tile_k"]
        and saved_params.get("top_entry_k") == RETRIEVAL_TOP_K["top_entry_k"]
        and saved_params.get("path_weights") == retrieval_weights
    )


def _variant_name(min_subcomponents: int, variant_name: str | None = None) -> str:
    name = variant_name or f"tile_minsubcomponents_{min_subcomponents}"
    if name in {".", ".."} or Path(name).name != name:
        raise ValueError(f"Variant name must be a single path component: {name!r}")
    return name


def _variant_paths(
    min_subcomponents: int,
    variant_name: str | None = None,
    retrieval_suffix: str | None = None,
) -> tuple[Path, Path, Path]:
    artifacts_dir = REPO_ROOT / "artifacts" / "InfoVQA"
    variant_name = _variant_name(min_subcomponents, variant_name)
    variant_dir = artifacts_dir / variant_name
    retrieval_name = variant_name
    if retrieval_suffix:
        if retrieval_suffix in {".", ".."} or Path(retrieval_suffix).name != retrieval_suffix:
            raise ValueError(
                f"Retrieval suffix must be a single path component: {retrieval_suffix!r}"
            )
        retrieval_name = f"{variant_name}_{retrieval_suffix}"
    retrieval_dir = (
        REPO_ROOT / "algorithm_results" / "InfoPathRAG" / "InfoVQA"
        / "retrieval" / retrieval_name
    )
    return artifacts_dir, variant_dir, retrieval_dir


def _run_qwen_stage(args: argparse.Namespace, min_subcomponents: int) -> None:
    from src.lilac.lcg_constructor import tile_infographics as tiler

    artifacts_dir, variant_dir, _ = _variant_paths(
        min_subcomponents, getattr(args, "variant_name", None)
    )
    tiles_dir = variant_dir / "tiles"
    process_dir = variant_dir / "process_tiles"
    processed_tiles_dir = variant_dir / "tiles_after_process"
    ocr_dir = variant_dir / "ocr_each_tile"
    facts_dir = variant_dir / "facts_each_tile"
    summaries_dir = variant_dir / "summaries"
    image_summaries_dir = summaries_dir / "image_summaries"

    print(f"\n==> min_subcomponents={min_subcomponents}: tiling", flush=True)
    manifest_path = tiles_dir / "manifest.json"
    manifest = _load_valid_manifest(manifest_path)
    if manifest is not None:
        print("[cache] Reusing generated tiles.", flush=True)
    manifest = _run_tracked_step(
        variant_dir,
        "tile_generation",
        [manifest_path, tiles_dir],
        lambda: manifest or tiler.prepare_tiled_inputs(
            DEFAULT_INPUT,
            tiles_dir,
            manifest_path,
            overlap=args.overlap,
            max_tiles=args.max_tiles,
            min_subcomponents=min_subcomponents,
            estimated_components_path=args.estimated_components,
        ),
        reused=manifest is not None,
    )

    boundary_manifest_path = process_dir / "boundary_manifest.json"
    boundary_manifest = _load_valid_manifest(
        boundary_manifest_path, require_boundaries=True
    )
    boundaries_reused = (
        boundary_manifest is not None
        and _boundaries_are_cached(boundary_manifest, process_dir)
    )
    if not boundaries_reused:
        print("==> Detecting tile boundaries", flush=True)
        def detect_boundaries():
            tiler.detect_tile_boundaries(manifest, process_dir, args.num_gpus)
            detected = _load_valid_manifest(
                boundary_manifest_path, require_boundaries=True
            )
            if detected is None:
                raise RuntimeError(
                    f"Boundary manifest was not produced: {boundary_manifest_path}"
                )
            return detected

        boundary_manifest = _run_tracked_step(
            variant_dir,
            "boundary_detection",
            [boundary_manifest_path, process_dir],
            detect_boundaries,
        )
    else:
        print("[cache] Reusing tile boundary results.", flush=True)
        boundary_manifest = _run_tracked_step(
            variant_dir,
            "boundary_detection",
            [boundary_manifest_path, process_dir],
            lambda: boundary_manifest,
            reused=True,
        )

    processed_manifest_path = processed_tiles_dir / "manifest.json"
    processed_manifest = _load_valid_manifest(processed_manifest_path)
    processed_tiles_reused = processed_manifest is not None
    if not processed_tiles_reused:
        print("==> Merging processed tiles", flush=True)
    processed_manifest = _run_tracked_step(
        variant_dir,
        "tile_merge",
        [processed_manifest_path, processed_tiles_dir],
        lambda: processed_manifest or tiler.merge_processed_tiles(
            boundary_manifest, processed_tiles_dir, process_dir
        ),
        reused=processed_tiles_reused,
    )
    if processed_tiles_reused:
        print("[cache] Reusing merged tiles.", flush=True)

    print("==> Extracting tile OCR and facts", flush=True)
    ocr_manifest_path = ocr_dir / "manifest.json"
    _run_tracked_step(
        variant_dir,
        "ocr_extraction",
        [ocr_manifest_path, ocr_dir / "raw"],
        lambda: tiler.extract_processed_ocr(
            processed_manifest, ocr_dir, ocr_dir / "raw", args.num_gpus
        ),
    )
    facts_manifest_path = facts_dir / "manifest.json"
    _run_tracked_step(
        variant_dir,
        "fact_extraction",
        [facts_manifest_path, facts_dir / "raw"],
        lambda: tiler.extract_facts_each_tile(
            processed_manifest, facts_dir, ocr_dir, facts_dir / "raw", args.num_gpus
        ),
    )

    _run_tracked_step(
        variant_dir,
        "image_summary_cache",
        [image_summaries_dir],
        lambda: _copy_image_summaries(
            artifacts_dir / "image_summaries" / "test",
            image_summaries_dir,
        ),
    )
    if args.generate_image_summaries:
        _run_tracked_step(
            variant_dir,
            "image_summaries",
            [image_summaries_dir],
            lambda: tiler.generate_image_summaries(
                processed_manifest, image_summaries_dir, args.num_gpus
            ),
        )
    else:
        _record_step(
            variant_dir,
            "image_summaries",
            "skipped",
            [image_summaries_dir],
        )
    if args.generate_tile_summaries:
        tile_records = [
            (tile, info["original"], Path(tile["path"]))
            for info in processed_manifest["infographics"]
            for tile in info["tiles"]
        ]
        _run_tracked_step(
            variant_dir,
            "tile_summaries",
            [summaries_dir / "tile_summaries"],
            lambda: tiler.generate_processed_tile_summaries(
                tile_records,
                summaries_dir,
                use_qwen_summaries=True,
                num_gpus=args.num_gpus,
            ),
        )
    else:
        _record_step(
            variant_dir,
            "tile_summaries",
            "skipped",
            [summaries_dir / "tile_summaries"],
        )

    print("==> Serializing variant", flush=True)
    _run_tracked_step(
        variant_dir,
        "serialization",
        [
            variant_dir / "serializations" / "image.json",
            variant_dir / "serializations" / "subimage.json",
            variant_dir / "serializations" / "tile_fact.json",
        ],
        lambda: tiler.serialize_processed_assets(
            processed_manifest,
            processed_tiles_dir,
            facts_dir,
            variant_dir,
            summaries_dir=summaries_dir,
            num_gpus=args.num_gpus,
        ),
    )


def _run_embedding_stage(args: argparse.Namespace, min_subcomponents: int) -> None:
    from src.lilac.lcg_constructor import tile_infographics as tiler

    artifacts_dir, variant_dir, _ = _variant_paths(
        min_subcomponents, getattr(args, "variant_name", None)
    )
    processed_manifest_path = variant_dir / "tiles_after_process" / "manifest.json"
    manifest = json.loads(processed_manifest_path.read_text(encoding="utf-8"))
    serializations_dir = variant_dir / "serializations"
    top_path = serializations_dir / "image.json"
    low_path = serializations_dir / "subimage.json"
    facts_path = serializations_dir / "tile_fact.json"
    embedding_dir = variant_dir / "embeddings" / "MM-Embed"

    reused_root = _reuse_case4_root_assets(
        artifacts_dir, manifest, top_path, embedding_dir
    )
    if reused_root:
        _record_step(
            variant_dir,
            "root_embedding_reuse",
            "reused",
            [top_path, embedding_dir / "image.pt", embedding_dir / "image.json"],
        )

    required_embeddings = [
        embedding_dir / f"{name}.{extension}"
        for name in ("image", "subimage", "tile_fact")
        for extension in ("pt", "json")
    ]
    embeddings_reused = all(
        path.is_file() and path.stat().st_size > 0
        for path in required_embeddings
    )
    if embeddings_reused:
        print("[cache] Reusing all embeddings.", flush=True)
    else:
        print("==> Embedding tiles and facts", flush=True)
    _run_tracked_step(
        variant_dir,
        "embedding",
        required_embeddings,
        lambda: None if embeddings_reused else tiler.embed_serializations(
            top_path,
            low_path,
            facts_path,
            variant_dir / "embeddings",
            args.num_gpus,
        ),
        reused=embeddings_reused,
    )


def _run_retrieval_stage(args: argparse.Namespace, min_subcomponents: int) -> None:
    import yaml

    from src.lilac.retriever.my_retriever import MyRetriever
    from src.lilac.retriever.retriever import RUN_CONFIG_PATH
    from src.utils.utils import read_yaml

    variant_name = _variant_name(
        min_subcomponents, getattr(args, "variant_name", None)
    )
    retrieval_suffix = getattr(args, "retrieval_suffix", None)
    run_name = (
        f"{variant_name}_{retrieval_suffix}" if retrieval_suffix else variant_name
    )
    _, variant_dir, retrieval_dir = _variant_paths(
        min_subcomponents, variant_name, retrieval_suffix
    )
    retrieval_weights = getattr(
        args, "retrieval_weights", RETRIEVAL_WEIGHTS
    )
    embedding_dir = variant_dir / "embeddings" / "MM-Embed"
    config = copy.deepcopy(read_yaml(RUN_CONFIG_PATH))
    config.update({
        "run_name": run_name,
        "run_mode": "infopathrag",
        "target_dataset": "InfoVQA",
        "embedding_model": "MM-Embed",
        "embedding_dir": str(embedding_dir),
        "tile_manifest": str(variant_dir / "tiles_after_process" / "manifest.json"),
        "tile_facts_dir": str(variant_dir / "facts_each_tile"),
        "force_overwrite": False,
    })
    config["top_level_embeddings"]["image"] = "image"
    config["low_level_embeddings"].update({
        "text": "tile_fact",
        "image": "subimage",
    })
    config["parameters"].update({
        **RETRIEVAL_TOP_K,
        "path_weights": retrieval_weights,
    })
    config_path = variant_dir / "retriever_config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    cache_path = variant_dir / "run_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    if cache.get("retrieval_complete") and _retrieval_output_is_complete(
        retrieval_dir, run_name, retrieval_weights
    ):
        print(f"[cache] Retrieval already complete for {run_name}.", flush=True)
        _record_step(
            variant_dir,
            "retrieval",
            "reused",
            [retrieval_dir / f"{run_name}.jsonl", retrieval_dir / "run_config.yaml"],
        )
        return
    if retrieval_dir.exists():
        shutil.rmtree(retrieval_dir)

    print(f"==> Retrieving InfoVQA for {run_name}", flush=True)
    _run_tracked_step(
        variant_dir,
        "retrieval",
        [retrieval_dir / f"{run_name}.jsonl", retrieval_dir / "run_config.yaml"],
        lambda: _run_and_record_retrieval(
            MyRetriever, config_path, variant_dir, retrieval_dir, run_name
        ),
    )


def _run_and_record_retrieval(
    retriever_class,
    config_path: Path,
    variant_dir: Path,
    retrieval_dir: Path,
    run_name: str,
):
    retriever_instance = retriever_class(config_path=str(config_path), cli_args=[])
    retriever_instance.run()
    cache_path = variant_dir / "run_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    cache["retrieval_complete"] = True
    _write_cache(cache_path, cache)
    print(f"==> Results: {retrieval_dir}", flush=True)


def _run_worker_stage(args: argparse.Namespace) -> None:
    if args.worker_stage in {"qwen", "embed", "retrieve"}:
        import torch

        visible_gpus = torch.cuda.device_count()
        if visible_gpus < args.num_gpus:
            raise RuntimeError(
                f"{args.worker_stage} stage requested {args.num_gpus} GPU(s), "
                f"but only {visible_gpus} are visible in its environment."
            )
    if args.worker_stage == "qwen":
        _run_qwen_stage(args, args.min_subcomponents[0])
    elif args.worker_stage == "embed":
        _run_embedding_stage(args, args.min_subcomponents[0])
    elif args.worker_stage == "retrieve":
        _configure_faiss_gpus(args.num_gpus)
        _run_retrieval_stage(args, args.min_subcomponents[0])
    else:
        raise ValueError(f"Unknown worker stage: {args.worker_stage}")


def _run_conda_worker(
    args: argparse.Namespace,
    min_subcomponents: int,
    stage: str,
) -> None:
    conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if not conda:
        raise RuntimeError(
            "Conda was not found. Activate Conda or set CONDA_EXE before running."
        )
    command = [
        conda,
        "run",
        "--no-capture-output",
        "--name",
        ENVIRONMENTS[stage],
        "python",
        "-u",
        str(Path(__file__).resolve()),
        "--worker-stage",
        stage,
        "--min-subcomponents",
        str(min_subcomponents),
        "--estimated-components",
        str(args.estimated_components.resolve()),
        "--max-tiles",
        str(args.max_tiles),
        "--overlap",
        str(args.overlap),
        "--num-gpus",
        str(args.num_gpus),
        "--retrieval-weights",
        *map(
            str,
            getattr(args, "retrieval_weights", RETRIEVAL_WEIGHTS),
        ),
    ]
    variant_name = getattr(args, "variant_name", None)
    if variant_name:
        command.extend(["--variant-name", variant_name])
    retrieval_suffix = getattr(args, "retrieval_suffix", None)
    if retrieval_suffix:
        command.extend(["--retrieval-suffix", retrieval_suffix])
    if args.generate_image_summaries:
        command.append("--generate-image-summaries")
    if args.generate_tile_summaries:
        command.append("--generate-tile-summaries")
    worker_env = os.environ.copy()
    if stage in LOCAL_MODEL_DIRS:
        model_dir = LOCAL_MODEL_DIRS[stage]
        if not model_dir.is_dir():
            raise FileNotFoundError(
                f"Expected local {stage} model directory: {model_dir}"
            )
        worker_env["HF_HUB_OFFLINE"] = "1"
        worker_env["TRANSFORMERS_OFFLINE"] = "1"
    _, variant_dir, _ = _variant_paths(
        min_subcomponents,
        variant_name,
        retrieval_suffix,
    )
    log_dir = variant_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{stage}.log"
    started_at = datetime.now(timezone.utc).isoformat()
    print(
        f"==> {stage} stage via {ENVIRONMENTS[stage]} "
        f"(log: {log_path})",
        flush=True,
    )
    _record_step(variant_dir, f"environment_{stage}", "running", [log_path])
    try:
        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(
                f"\n===== START {stage} env={ENVIRONMENTS[stage]} "
                f"{started_at} =====\n"
            )
            log_file.flush()
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                cwd=REPO_ROOT,
                env=worker_env,
            )
            if process.stdout is None:
                raise RuntimeError("Could not capture worker output.")
            for line in process.stdout:
                print(line, end="", flush=True)
                log_file.write(line)
                log_file.flush()
            return_code = process.wait()
            finished_at = datetime.now(timezone.utc).isoformat()
            log_file.write(f"===== EXIT {return_code} {finished_at} =====\n")
            log_file.flush()
        if return_code:
            raise subprocess.CalledProcessError(return_code, command)
    except Exception as exc:
        _record_step(
            variant_dir,
            f"environment_{stage}",
            "failed",
            [log_path],
            str(exc),
        )
        raise
    _record_step(variant_dir, f"environment_{stage}", "completed", [log_path])
    print(f"==> {stage} stage complete.", flush=True)


def _build_variant(args: argparse.Namespace, min_subcomponents: int) -> None:
    artifacts_dir = REPO_ROOT / "artifacts" / "InfoVQA"
    variant_name = _variant_name(
        min_subcomponents, getattr(args, "variant_name", None)
    )
    variant_dir = artifacts_dir / variant_name
    retrieval_suffix = getattr(args, "retrieval_suffix", None)
    _, _, retrieval_dir = _variant_paths(
        min_subcomponents, variant_name, retrieval_suffix
    )

    if variant_dir.is_symlink() or retrieval_dir.is_symlink():
        raise ValueError("Refusing to overwrite a symlinked experiment path.")
    if args.overwrite:
        if variant_dir.exists():
            shutil.rmtree(variant_dir)
        if retrieval_dir.exists():
            shutil.rmtree(retrieval_dir)
    elif retrieval_dir.exists() and not variant_dir.exists():
        raise RuntimeError(
            f"Found retrieval output without cached artifacts at {variant_dir}; "
            "pass --overwrite to rebuild."
        )

    variant_dir.mkdir(parents=True, exist_ok=True)
    cache_path = variant_dir / "run_cache.json"
    cache = _load_or_create_cache(
        cache_path,
        _cache_spec(args, artifacts_dir, min_subcomponents),
        args.overwrite,
    )
    _write_cache(cache_path, cache)

    for stage in ("qwen", "embed", "retrieve"):
        _run_conda_worker(args, min_subcomponents, stage)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--worker-stage",
        choices=tuple(ENVIRONMENTS),
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--min-subcomponents",
        type=int,
        nargs="+",
        default=[2, 1, 8],
        help="Additional tile density values to compare (default: 2 1 8; excludes 4).",
    )
    parser.add_argument(
        "--estimated-components",
        type=Path,
        default=DEFAULT_ESTIMATES,
    )
    parser.add_argument("--max-tiles", type=int, default=4)
    parser.add_argument("--variant-name", default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--retrieval-suffix", default=None, help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--retrieval-weights",
        type=float,
        nargs=3,
        default=RETRIEVAL_WEIGHTS,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--overlap", type=int, default=0)
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=8,
        help="GPUs used for Qwen/MM-Embed and, by default, FAISS (default: 8).",
    )
    parser.add_argument("--generate-image-summaries", action="store_true")
    parser.add_argument("--generate-tile-summaries", action="store_true")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only the selected variant's artifacts and retrieval output.",
    )
    args = parser.parse_args()

    if any(value < 1 for value in args.min_subcomponents):
        parser.error("--min-subcomponents values must be positive integers.")
    if len(set(args.min_subcomponents)) != len(args.min_subcomponents):
        parser.error("--min-subcomponents values must be unique.")
    if args.variant_name:
        try:
            _variant_name(args.min_subcomponents[0], args.variant_name)
        except ValueError as exc:
            parser.error(str(exc))
    if args.num_gpus < 1:
        parser.error("--num-gpus must be at least 1.")
    if len(args.retrieval_weights) != 3:
        parser.error("--retrieval-weights requires exactly three values.")

    if args.worker_stage:
        _run_worker_stage(args)
        return

    _configure_faiss_gpus(args.num_gpus)

    for min_subcomponents in args.min_subcomponents:
        _build_variant(args, min_subcomponents)


if __name__ == "__main__":
    main()
