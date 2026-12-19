#!/usr/bin/env python3
"""Run controlled InfoPathRAG candidate-generation and path-score ablations."""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import tempfile
import time
import uuid
from collections import defaultdict
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_topk_grid_search_minsubcomponents6_maxtiles4 import (
    _build_retriever_grid_cache,
)
from src.lilac.retriever.my_retriever import MyRetriever
from src.utils.utils import read_json_or_jsonl

VARIANT_DIR = (
    REPO_ROOT
    / "artifacts"
    / "InfoVQA"
    / "tile_minsubcomponents_6_max_tiles_4_estimated_full_batch"
)
LILAC_RETRIEVAL = (
    REPO_ROOT
    / "algorithm_results_lilac"
    / "LILaC"
    / "InfoVQA"
    / "retrieval"
    / "mmembed_22081405"
    / "mmembed_22081405.jsonl"
)
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT
    / "algorithm_results"
    / "InfoPathRAG"
    / "InfoVQA"
    / "component_ablation_min6_max4_r16_t8_e32_doc30"
)
DOC_LIMIT = 30
CANDIDATE_STRATEGIES = {
    "flat_facts": "flat",
    "root_facts": "root",
    "tile_facts": "tile",
    "root_tile_facts": "root_tile",
}
RANKING_CONFIGS = {
    "root_tile_fact_only": (1.0, 0.0, 0.0),
    "root_tile_fact_tile": (0.8, 0.2, 0.0),
    "root_tile_fact_root": (0.8, 0.0, 0.2),
    "root_tile_equal_fusion": (1 / 3, 1 / 3, 1 / 3),
    "root_tile_weighted_fusion": (0.4, 0.3, 0.3),
}


def _doc_id(value: object) -> str:
    name = Path(str(value)).name
    for suffix in (".jpeg", ".jpg", ".png", ".json"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _gold_by_qid(qa_path: Path) -> dict[str, str]:
    gold = {}
    for item in read_json_or_jsonl(str(qa_path)):
        qid = item.get("qid", item.get("questionId"))
        evidences = item.get("evidences") or []
        image = next(
            (
                evidence.get("gold_image")
                for evidence in evidences
                if evidence.get("gold_image") is not None
            ),
            item.get("image_local_name"),
        )
        if qid is not None and image is not None:
            gold[str(qid)] = _doc_id(image)
    return gold


def _load_jsonl_by_qid(path: Path) -> dict[str, dict]:
    records = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            qid = str(record["qid"])
            if qid in records:
                raise ValueError(f"Duplicate qid {qid!r} in {path}:{line_number}")
            records[qid] = record
    return records


def _lilac_docs(record: dict) -> list[str]:
    docs = []
    seen = set()
    for unit in record.get("retrieved_units", []):
        nodes = unit.get("nodes", [])
        if len(nodes) != 1 or not nodes[0]:
            raise ValueError(
                "Expected one-node LILaC units in this run; refusing to infer "
                f"document rank from {unit!r}"
            )
        doc = _doc_id(nodes[0][0])
        if doc not in seen:
            seen.add(doc)
            docs.append(doc)
    return docs[:DOC_LIMIT]


def _docs_from_ranked_paths(paths: list[dict]) -> list[str]:
    docs = []
    seen = set()
    for path in paths:
        root = path.get("root_id")
        if root is None:
            nodes = path.get("nodes", [])
            root = nodes[0] if nodes else None
        if not root:
            continue
        doc = _doc_id(root[0])
        if doc not in seen:
            seen.add(doc)
            docs.append(doc)
            if len(docs) == DOC_LIMIT:
                break
    return docs


def _candidate_doc_ids(candidate_paths: list[dict]) -> set[str]:
    return {
        _doc_id(path["root_id"][0])
        for path in candidate_paths
        if path.get("root_id")
    }


def _make_row(
    qid: str,
    gold: str,
    method: str,
    docs: list[str],
    candidate_facts: int,
    candidate_docs: set[str],
    fact_search_k: int | None = None,
    output_budget: int | None = None,
) -> dict:
    if output_budget is not None:
        if output_budget < 0:
            raise ValueError(f"Invalid output budget: {output_budget}")
        docs = docs[:output_budget]
    rank = docs.index(gold) + 1 if gold in docs else None
    return {
        "qid": qid,
        "gold_doc": gold,
        "method": method,
        "candidate_fact_count": candidate_facts,
        "candidate_doc_count": len(candidate_docs),
        "gold_in_candidate_pool": gold in candidate_docs,
        "fact_search_k": fact_search_k,
        "output_budget": output_budget,
        "output_unique_docs": len(docs),
        "budget_fulfilled": output_budget is None or len(docs) == output_budget,
        "gold_rank": rank,
        "retrieved_docs": docs,
    }


def _flat_fact_docs(retriever: MyRetriever, query_vec) -> tuple[list[str], int, int, set[str]]:
    fact_index = retriever.info_level_to_indexer["fact"]
    fact_to_parent, indexed_facts = retriever._get_infopathrag_maps(fact_index)
    full_candidate_docs = {
        _doc_id(root[0])
        for fact in indexed_facts
        for root, _ in fact_to_parent.get(fact, [])
    }
    total_facts = int(fact_index._faiss_index.ntotal)
    search_k = min(256, total_facts)
    docs = []
    seen = set()
    while total_facts:
        results = fact_index.knn_search(query_vec, top_k=search_k)
        docs = []
        seen.clear()
        for result in results:
            fact = retriever._target_parts(result["target"])
            for root, _ in fact_to_parent.get(fact, []):
                doc = _doc_id(root[0])
                if doc not in seen:
                    seen.add(doc)
                    docs.append(doc)
                    if len(docs) == DOC_LIMIT:
                        break
            if len(docs) == DOC_LIMIT:
                break
        if len(docs) == DOC_LIMIT or search_k == total_facts:
            break
        search_k = min(search_k * 2, total_facts)
    return docs, search_k, len(indexed_facts), full_candidate_docs


def _rank_all_candidates(
    retriever: MyRetriever, base_result: dict, weights: tuple[float, float, float]
) -> dict:
    candidates = base_result.get("candidate_paths", [])
    if not candidates:
        return dict(base_result, selected_paths=[], retrieved_paths=[])
    return retriever.rerank_infovqa_paths(
        base_result,
        path_weights=weights,
        normalization="raw",
        missing_path_policy="error",
        k_ret=len(candidates),
    )


def _metric_values(rows: list[dict], k: int) -> list[float]:
    result = []
    for row in rows:
        rank = row["gold_rank"]
        result.append(1 / rank if rank is not None and rank <= k else 0.0)
    return result


def _summarize(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("Cannot summarize an empty result set")
    result = {
        "num_queries": len(rows),
        "Recall@1": sum(row["gold_rank"] == 1 for row in rows) / len(rows),
        "Recall@3": sum(
            row["gold_rank"] is not None and row["gold_rank"] <= 3
            for row in rows
        ) / len(rows),
        "Recall@10": sum(
            row["gold_rank"] is not None and row["gold_rank"] <= 10
            for row in rows
        ) / len(rows),
        "MRR@3": statistics.mean(_metric_values(rows, 3)),
        "MRR@10": statistics.mean(_metric_values(rows, 10)),
        "candidate_recall": sum(row["gold_in_candidate_pool"] for row in rows)
        / len(rows),
        "avg_candidate_facts": statistics.mean(
            row["candidate_fact_count"] for row in rows
        ),
        "avg_candidate_docs": statistics.mean(
            row["candidate_doc_count"] for row in rows
        ),
        "avg_output_unique_docs": statistics.mean(
            row["output_unique_docs"] for row in rows
        ),
        "queries_with_30_docs": sum(
            row["output_unique_docs"] == DOC_LIMIT for row in rows
        ),
    }
    if rows[0].get("output_budget") is not None:
        result["queries_matching_output_budget"] = sum(
            row["budget_fulfilled"] for row in rows
        )
    return result


def _paired_comparison(
    left_name: str, left_rows: list[dict], right_name: str, right_rows: list[dict]
) -> list[dict]:
    from scipy.stats import binomtest, wilcoxon

    left = {row["qid"]: row for row in left_rows}
    right = {row["qid"]: row for row in right_rows}
    if left.keys() != right.keys():
        raise ValueError(f"Query sets differ for {left_name} and {right_name}")
    output = []
    qids = sorted(left)
    for metric, cutoff in (
        ("Recall@1", 1),
        ("Recall@3", 3),
        ("Recall@10", 10),
        ("MRR@3", 3),
        ("MRR@10", 10),
    ):
        left_values = []
        right_values = []
        for qid in qids:
            lrank = left[qid]["gold_rank"]
            rrank = right[qid]["gold_rank"]
            if metric.startswith("Recall"):
                left_values.append(lrank is not None and lrank <= cutoff)
                right_values.append(rrank is not None and rrank <= cutoff)
            else:
                left_values.append(
                    1 / lrank if lrank is not None and lrank <= cutoff else 0.0
                )
                right_values.append(
                    1 / rrank if rrank is not None and rrank <= cutoff else 0.0
                )
        wins = sum(lvalue > rvalue for lvalue, rvalue in zip(left_values, right_values))
        losses = sum(rvalue > lvalue for lvalue, rvalue in zip(left_values, right_values))
        deltas = [
            float(lvalue) - float(rvalue)
            for lvalue, rvalue in zip(left_values, right_values)
        ]
        if metric.startswith("Recall"):
            pvalue = (
                1.0
                if wins + losses == 0
                else float(
                    binomtest(
                        min(wins, losses),
                        wins + losses,
                        0.5,
                        alternative="two-sided",
                    ).pvalue
                )
            )
            test = "mcnemar_exact"
        else:
            pvalue = (
                1.0
                if not any(deltas)
                else float(wilcoxon(deltas, alternative="two-sided").pvalue)
            )
            test = "wilcoxon_signed_rank"
        output.append(
            {
                "left": left_name,
                "right": right_name,
                "metric": metric,
                "left_mean": statistics.mean(left_values),
                "right_mean": statistics.mean(right_values),
                "mean_paired_delta": statistics.mean(deltas),
                "left_only_better_queries": wins,
                "right_only_better_queries": losses,
                "ties": len(qids) - wins - losses,
                "test": test,
                "pvalue": pvalue,
                "pvalue_holm": None,
            }
        )
    return output


def _apply_holm(rows: list[dict]) -> None:
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        family = row["family"]
        groups[(family, row["metric"])].append(index)
    for indices in groups.values():
        ordered = sorted(indices, key=lambda index: rows[index]["pvalue"])
        running_max = 0.0
        count = len(ordered)
        for rank, index in enumerate(ordered):
            adjusted = min(1.0, (count - rank) * rows[index]["pvalue"])
            running_max = max(running_max, adjusted)
            rows[index]["pvalue_holm"] = running_max


def _write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _configure_retriever(run_name: str) -> MyRetriever:
    config_path = VARIANT_DIR / "retriever_config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["embedding_dir"] = str(VARIANT_DIR / "embedding_retest" / "MM-Embed")
    config["tile_manifest"] = str(
        VARIANT_DIR / "tiles_after_process" / "manifest.json"
    )
    config["tile_facts_dir"] = str(VARIANT_DIR / "facts_each_tile")
    config["force_overwrite"] = True
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".yaml", delete=False
    ) as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
        temporary_config = Path(handle.name)
    try:
        return MyRetriever(
            config_path=str(temporary_config),
            cli_args=[
                "--run_mode", "infopathrag",
                "--target_dataset", "InfoVQA",
                "--run_name", run_name,
                "--force_overwrite", "True",
            ],
        )
    finally:
        temporary_config.unlink(missing_ok=True)


def _verify_common_query_embeddings() -> None:
    import hashlib

    locations = (
        REPO_ROOT / "artifacts" / "InfoVQA" / "embeddings" / "MM-Embed",
        REPO_ROOT
        / "artifacts_lilac"
        / "artifacts"
        / "InfoVQA"
        / "embeddings"
        / "MM-Embed",
    )
    for filename in ("query.pt", "query.json"):
        hashes = [
            hashlib.sha256((location / filename).read_bytes()).hexdigest()
            for location in locations
        ]
        if hashes[0] != hashes[1]:
            raise ValueError(
                f"InfoPathRAG and LILaC query embeddings differ: {filename}"
            )


def run(args: argparse.Namespace) -> dict:
    required = (
        VARIANT_DIR / "retriever_config.yaml",
        VARIANT_DIR / "tiles_after_process" / "manifest.json",
        VARIANT_DIR / "facts_each_tile",
        VARIANT_DIR / "embedding_retest" / "MM-Embed" / "tile_fact.pt",
        LILAC_RETRIEVAL,
        args.qa_path,
    )
    missing = [path for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing experiment inputs: " + ", ".join(map(str, missing))
        )
    if args.output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: {args.output_dir}"
        )
    _verify_common_query_embeddings()
    gold = _gold_by_qid(args.qa_path)
    lilac_records = _load_jsonl_by_qid(LILAC_RETRIEVAL)
    if set(gold) != set(lilac_records):
        raise ValueError(
            "LILaC output and labeled InfoVQA query sets do not match."
        )

    run_name = f"component_ablation_min6_max4_{uuid.uuid4().hex[:12]}"
    retriever = _configure_retriever(run_name)
    retriever._save_candidate_details = False
    qids = [
        str(qid)
        for qid in retriever._questions_manager.get_qid_list()
        if str(qid) in gold
    ]
    if set(qids) != set(gold):
        raise ValueError(
            f"Query embeddings and labels differ: {len(qids)} embeddings, "
            f"{len(gold)} labels."
        )
    _build_retriever_grid_cache(retriever)
    args.output_dir.mkdir(parents=True)

    lilac_rows = []
    lilac_budgets = {}
    for qid in qids:
        docs = _lilac_docs(lilac_records[qid])
        lilac_budgets[qid] = len(docs)
        lilac_rows.append(
            _make_row(
                qid,
                gold[qid],
                "LILaC",
                docs,
                0,
                set(docs),
                output_budget=len(docs) if args.match_lilac_budget else None,
            )
        )
    by_method: dict[str, list[dict]] = defaultdict(list)

    for index, qid in enumerate(qids, start=1):
        query = retriever._questions_manager.get_question_instance_by_qid(qid)
        query_vec = query.get_embedding()
        flat_docs, search_k, all_fact_count, all_fact_docs = _flat_fact_docs(
            retriever, query_vec
        )
        by_method["flat_facts"].append(
            _make_row(
                qid, gold[qid], "flat_facts", flat_docs,
                all_fact_count, all_fact_docs, fact_search_k=search_k,
                output_budget=(
                    lilac_budgets[qid] if args.match_lilac_budget else None
                ),
            )
        )

        candidate_results = {}
        for method in ("root_facts", "tile_facts", "root_tile_facts"):
            started = time.perf_counter()
            base = retriever.retrieve_infopathrag(
                qid=qid,
                query_vec=query_vec,
                candidate_strategy=CANDIDATE_STRATEGIES[method],
                ranking_strategy="fact_only",
                root_k=args.root_k,
                tile_k=args.tile_k,
                top_entry_k=args.top_entry_k,
                path_weights=(1.0, 0.0, 0.0),
                normalization="raw",
            )
            ranked = _rank_all_candidates(retriever, base, (1.0, 0.0, 0.0))
            candidate_paths = base.get("candidate_paths", [])
            candidate_docs = _candidate_doc_ids(candidate_paths)
            candidate_facts = len(
                {tuple(path["fact_id"]) for path in candidate_paths}
            )
            row = _make_row(
                qid,
                gold[qid],
                method,
                _docs_from_ranked_paths(ranked.get("selected_paths", [])),
                candidate_facts,
                candidate_docs,
                output_budget=(
                    lilac_budgets[qid] if args.match_lilac_budget else None
                ),
            )
            row["query_runtime_ms"] = (time.perf_counter() - started) * 1000
            by_method[method].append(row)
            if method == "root_tile_facts":
                candidate_results[method] = base

        root_tile_base = candidate_results["root_tile_facts"]
        for method, weights in RANKING_CONFIGS.items():
            started = time.perf_counter()
            ranked = _rank_all_candidates(retriever, root_tile_base, weights)
            candidate_paths = root_tile_base.get("candidate_paths", [])
            row = _make_row(
                qid,
                gold[qid],
                method,
                _docs_from_ranked_paths(ranked.get("selected_paths", [])),
                len({tuple(path["fact_id"]) for path in candidate_paths}),
                _candidate_doc_ids(candidate_paths),
                output_budget=(
                    lilac_budgets[qid] if args.match_lilac_budget else None
                ),
            )
            row["weights"] = list(weights)
            row["query_runtime_ms"] = (time.perf_counter() - started) * 1000
            by_method[method].append(row)

        if index == 1 or index % 25 == 0 or index == len(qids):
            print(f"Processed query {index}/{len(qids)} ({qid})", flush=True)

    summaries = {"LILaC": _summarize(lilac_rows)}
    for method, rows in by_method.items():
        summaries[method] = _summarize(rows)

    comparisons = []
    for method, rows in by_method.items():
        comparisons.extend(
            dict(row, family="system_vs_lilac")
            for row in _paired_comparison(method, rows, "LILaC", lilac_rows)
        )
    for method in ("root_tile_fact_tile", "root_tile_fact_root",
                   "root_tile_equal_fusion", "root_tile_weighted_fusion"):
        comparisons.extend(
            dict(row, family="score_ablation_vs_fact_only")
            for row in _paired_comparison(
                method, by_method[method], "root_tile_fact_only",
                by_method["root_tile_fact_only"],
            )
        )
    for method in ("root_facts", "tile_facts", "root_tile_facts"):
        comparisons.extend(
            dict(row, family="candidate_ablation_vs_flat")
            for row in _paired_comparison(
                method, by_method[method], "flat_facts", by_method["flat_facts"]
            )
        )
    _apply_holm(comparisons)

    matched_methods = (
        "flat_facts",
        "root_tile_facts",
        "root_tile_fact_only",
        "root_tile_fact_tile",
        "root_tile_fact_root",
        "root_tile_equal_fusion",
        "root_tile_weighted_fusion",
    )
    budget_audit = {
        method: {
            "queries_matching_lilac_budget": sum(
                row["budget_fulfilled"] for row in by_method[method]
            ),
            "queries": len(by_method[method]),
            "average_output_docs": statistics.mean(
                row["output_unique_docs"] for row in by_method[method]
            ),
        }
        for method in matched_methods
    } if args.match_lilac_budget else {}

    for method, rows in by_method.items():
        _write_rows(args.output_dir / f"{method}_per_query.jsonl", rows)
    _write_rows(args.output_dir / "lilac_per_query.jsonl", lilac_rows)
    with (args.output_dir / "summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        fields = ["method", *next(iter(summaries.values())).keys()]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for method, summary in summaries.items():
            writer.writerow({"method": method, **summary})
    with (args.output_dir / "paired_tests.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        fields = list(comparisons[0])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(comparisons)
    report = {
        "num_queries": len(qids),
        "document_cutoff": DOC_LIMIT,
        "candidate_parameters": {
            "root_k": args.root_k,
            "tile_k": args.tile_k,
            "top_entry_k": args.top_entry_k,
        },
        "matched_lilac_budget": args.match_lilac_budget,
        "budget_audit": budget_audit,
        "ranking_weights_order": ["fact", "tile", "root"],
        "lilac_run_config": str(
            REPO_ROOT
            / "algorithm_results_lilac"
            / "LILaC"
            / "InfoVQA"
            / "retrieval"
            / "mmembed_22081405"
            / "run_config.yaml"
        ),
        "infopathrag_embeddings": str(
            VARIANT_DIR / "embedding_retest" / "MM-Embed"
        ),
        "lilac_embeddings": str(
            REPO_ROOT
            / "artifacts_lilac"
            / "artifacts"
            / "InfoVQA"
            / "embeddings"
            / "MM-Embed"
        ),
        "query_embedding_files_match": True,
        "summaries": summaries,
        "paired_tests": comparisons,
        "notes": [
            "LILaC and InfoPathRAG node IDs are not compared directly; each output is mapped to its source infographic.",
            "InfoPathRAG ranks all candidate paths, then deduplicates to at most 30 unique infographic documents.",
            "Flat-fact search increases its fact top-k until 30 unique documents are found or the index is exhausted.",
            (
                "When matched_lilac_budget is enabled, each InfoPathRAG ranking is truncated to the number of unique documents LILaC returned for that query; budget_audit reports any candidate shortages."
                if args.match_lilac_budget
                else "Per-query LILaC document budgets are not matched."
            ),
            "LILaC retrieval timing is not compared because its timing covers a different set of pipeline stages.",
        ],
    }
    (args.output_dir / "analysis.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summaries, indent=2), flush=True)
    print(f"Analysis saved to {args.output_dir}", flush=True)
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--qa-path", type=Path,
        default=REPO_ROOT / "datasets" / "InfoVQA" / "QAs_test.json",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR
    )
    parser.add_argument("--root-k", type=int, default=16)
    parser.add_argument("--tile-k", type=int, default=8)
    parser.add_argument("--top-entry-k", type=int, default=32)
    parser.add_argument(
        "--match-lilac-budget",
        action="store_true",
        help="Truncate each method to LILaC's per-query unique-document count.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(_parse_args())
