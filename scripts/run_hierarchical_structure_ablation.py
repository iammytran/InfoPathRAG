#!/usr/bin/env python3
"""Run an InfoVQA ablation for hierarchical candidate pruning.

The four variants are:

* flat_facts: all indexed facts;
* root_facts: top-50 roots, then all descendant facts;
* tile_facts: top-50 tiles, then all descendant facts;
* root_tile_facts: top-50 roots and tiles merged by raw similarity, then the
  top-50 entry nodes and all their descendant facts.

No root/tile/fact score fusion is used. Facts are ranked by fact similarity
only, and FAISS is used for root, tile, and fact nearest-neighbor retrieval.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT_PATH = Path(__file__).resolve().parents[1]
if str(REPO_ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_PATH))

from src.lilac.retriever.my_retriever import MyRetriever
from src.utils.utils import REPO_ROOT, read_json_or_jsonl


VARIANTS = ("flat_facts", "root_facts", "tile_facts", "root_tile_facts")
VARIANT_LABELS = {
    "flat_facts": "Flat facts retrieval",
    "root_facts": r"Root $\rightarrow$ facts",
    "tile_facts": r"Tile $\rightarrow$ facts",
    "root_tile_facts": r"Root + tile $\rightarrow$ facts",
}


def _doc(value: object) -> str:
    name = Path(str(value)).name
    for suffix in (".jpeg", ".jpg", ".png", ".json"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _gold_by_qid(qas: list[dict]) -> dict[str, str]:
    gold = {}
    for item in qas:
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
            gold[str(qid)] = _doc(image)
    return gold


def _question_ids(retriever: MyRetriever, gold: dict[str, str]) -> list[str]:
    return [
        str(qid)
        for qid in retriever._questions_manager.get_qid_list()
        if str(qid) in gold
    ]


def _selected_entries(
    retriever: MyRetriever,
    query_vec,
    root_k: int,
    tile_k: int,
    entry_k: int,
    variant: str,
) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """Return selected root/tile targets using raw FAISS similarities."""
    root_index = retriever.info_level_to_indexer["root"]
    tile_index = retriever.info_level_to_indexer["tile"]
    roots = [
        (retriever._target_parts(row["target"]), float(row["score"]))
        for row in root_index.knn_search(query_vec, top_k=root_k)
        if retriever._is_infographic_target(row["target"])
    ]
    tiles = [
        (retriever._target_parts(row["target"]), float(row["score"]))
        for row in tile_index.knn_search(query_vec, top_k=tile_k)
        if retriever._is_tile_target(row["target"])
    ]

    if variant == "root_facts":
        return {target for target, _ in roots[:root_k]}, set()
    if variant == "tile_facts":
        return set(), {target for target, _ in tiles[:tile_k]}

    merged = dict(roots + tiles)
    selected = {
        target
        for target, _ in sorted(
            merged.items(), key=lambda item: item[1], reverse=True
        )[:entry_k]
    }
    return (
        {target for target in selected if retriever._is_infographic_target(target)},
        {target for target in selected if retriever._is_tile_target(target)},
    )


def _candidate_facts(
    retriever: MyRetriever,
    selected_roots: set[tuple[str, str]],
    selected_tiles: set[tuple[str, str]],
    variant: str,
) -> set[tuple[str, str]]:
    fact_to_parent, indexed_facts = retriever._get_infopathrag_maps(
        retriever.info_level_to_indexer["fact"]
    )
    if variant == "flat_facts":
        return set(indexed_facts)

    return {
        fact
        for fact, paths in fact_to_parent.items()
        if fact in indexed_facts
        and any(
            root in selected_roots
            or tile in selected_tiles
            for root, tile in paths
        )
    }


def _retrieved_docs(result: dict) -> list[str]:
    docs = []
    for path in result.get("retrieved_paths", []):
        nodes = path.get("nodes", [])
        if nodes and nodes[0]:
            document = _doc(nodes[0][0])
            if document not in docs:
                docs.append(document)
    return docs


def _flat_faiss_paths(
    retriever: MyRetriever,
    query_vec,
    top_k: int,
) -> list[dict]:
    """Retrieve flat facts directly from the fact FAISS index."""
    fact_index = retriever.info_level_to_indexer["fact"]
    fact_to_parent, _ = retriever._get_infopathrag_maps(fact_index)
    paths = []
    seen_facts = set()
    for row in fact_index.knn_search(query_vec, top_k=top_k):
        fact = retriever._target_parts(row["target"])
        if fact in seen_facts:
            continue
        seen_facts.add(fact)
        parents = fact_to_parent.get(fact, [])
        if not parents:
            parents = [((fact[0], "i_1"), (fact[0], "i_1_t0001"))]
        root, tile = parents[0]
        paths.append(
            {
                "nodes": [list(root), list(tile), list(fact)],
                "edges": [[root[1], tile[1]], [tile[1], fact[1]]],
                "score": float(row["score"]),
                "specific_scores": {},
                "type": "path",
            }
        )
    return paths


def _metrics(rows: list[dict]) -> dict[str, float]:
    def timing_stats(key: str) -> dict[str, float]:
        values = sorted(row[key] for row in rows)
        p95_index = min(len(values) - 1, int(0.95 * len(values)))
        return {
            "mean": statistics.mean(values),
            "median": statistics.median(values),
            "p95": values[p95_index],
        }

    def recall_at(k: int) -> float:
        return sum(
            row["gold"] in row["retrieved_docs"][:k] for row in rows
        ) / len(rows)

    def mrr_at(k: int) -> float:
        values = []
        for row in rows:
            docs = row["retrieved_docs"][:k]
            values.append(1 / (docs.index(row["gold"]) + 1) if row["gold"] in docs else 0)
        return sum(values) / len(values)

    candidate_generation = timing_stats("candidate_generation_time_seconds")
    fact_ranking = timing_stats("fact_ranking_time_seconds")
    total = timing_stats("total_retrieval_time_seconds")
    return {
        "recall@1": recall_at(1),
        "recall@3": recall_at(3),
        "mrr@3": mrr_at(3),
        "mrr@10": mrr_at(10),
        "avg_candidate_facts": statistics.mean(
            row["candidate_facts"] for row in rows
        ),
        "candidate_generation_time_seconds": candidate_generation,
        "fact_ranking_time_seconds": fact_ranking,
        "total_retrieval_time_seconds": total,
        # Backward-compatible alias for earlier summary consumers.
        "avg_retrieval_time_seconds": total["mean"],
    }


def _latex_table(summaries: dict[str, dict]) -> str:
    """Render the ablation summaries as a publication-ready LaTeX table."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Effect of hierarchical candidate generation on InfoVQA retrieval. "
        r"Timing columns report mean seconds per query.}",
        r"\label{tab:hierarchical-structure-ablation}",
        r"\begin{tabular}{l|cccc|c|ccc}",
        r"\toprule",
        r"Candidate Generation Variant & R@1 & R@3 & MRR@3 & MRR@10 "
        r"& Avg. facts & Cand. gen. (s) & Fact rank. (s) & Total (s) \\",
        r"\midrule",
    ]
    for variant in VARIANTS:
        summary = summaries[variant]
        lines.append(
            f"{VARIANT_LABELS[variant]} & "
            f"{100 * summary['recall@1']:.2f} & "
            f"{100 * summary['recall@3']:.2f} & "
            f"{100 * summary['mrr@3']:.2f} & "
            f"{100 * summary['mrr@10']:.2f} & "
            f"{summary['avg_candidate_facts']:,.2f} & "
            f"{summary['candidate_generation_time_seconds']['mean']:.3f} & "
            f"{summary['fact_ranking_time_seconds']['mean']:.3f} & "
            f"{summary['total_retrieval_time_seconds']['mean']:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def _latex_commentary(summaries: dict[str, dict]) -> str:
    """Render a concise, evidence-based interpretation for the paper."""
    flat = summaries["flat_facts"]
    hierarchical = summaries["root_tile_facts"]
    fact_reduction = (
        1 - hierarchical["avg_candidate_facts"] / flat["avg_candidate_facts"]
    ) * 100
    total_ratio = (
        hierarchical["total_retrieval_time_seconds"]["mean"]
        / flat["total_retrieval_time_seconds"]["mean"]
    )
    return (
        r"\paragraph{Ablation discussion.} "
        f"Root + tile $\\rightarrow$ facts reduces the average candidate-fact "
        f"pool by {fact_reduction:.1f}\\% relative to flat fact retrieval. "
        "This indicates that the hierarchical structure effectively prunes "
        "the fact search space before fact ranking. However, the end-to-end "
        "latency should be interpreted together with the timing breakdown: "
        "hierarchical retrieval adds root/tile search, entry merging, and "
        "graph-expansion overhead. In this experiment, the Root + tile "
        f"variant has a mean total latency of "
        f"{hierarchical['total_retrieval_time_seconds']['mean']:.3f}~s/query "
        f"versus {flat['total_retrieval_time_seconds']['mean']:.3f}~s/query "
        f"for flat retrieval (ratio {total_ratio:.2f}$\\times$). "
        "Therefore, the ablation supports reduced candidate-space size and "
        "lower fact-ranking workload, but does not by itself establish a "
        "lower end-to-end wall-clock latency."
    )


def run(args: argparse.Namespace) -> dict:
    qas = read_json_or_jsonl(args.qa_path)
    gold = _gold_by_qid(qas)
    retriever = MyRetriever(
        cli_args=[
            "--run_mode", "infopathrag",
            "--target_dataset", "InfoVQA",
            "--run_name", "hierarchical_structure_ablation",
            "--force_overwrite", "True",
        ]
    )
    retriever._save_candidate_details = True
    qids = _question_ids(retriever, gold)
    if not qids:
        raise ValueError("No matching InfoVQA qids were found.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}

    for variant in VARIANTS:
        rows = []
        for index, qid in enumerate(qids, start=1):
            query_vec = (
                retriever._questions_manager
                .get_question_instance_by_qid(qid)
                .get_embedding()
            )
            started = time.perf_counter()
            if variant == "flat_facts":
                selected_roots, selected_tiles = set(), set()
                candidate_generation_seconds = 0.0
                ranking_started = time.perf_counter()
                retrieved_paths = _flat_faiss_paths(
                    retriever, query_vec, args.retrieved_facts_k
                )
                fact_ranking_seconds = time.perf_counter() - ranking_started
                candidate_fact_count = len(
                    retriever._get_infopathrag_maps(
                        retriever.info_level_to_indexer["fact"]
                    )[1]
                )
            else:
                candidate_started = time.perf_counter()
                selected_roots, selected_tiles = _selected_entries(
                    retriever,
                    query_vec,
                    args.root_k,
                    args.tile_k,
                    args.entry_k,
                    variant,
                )
                candidate_facts = _candidate_facts(
                    retriever, selected_roots, selected_tiles, variant
                )
                candidate_generation_seconds = time.perf_counter() - candidate_started
                ranking_started = time.perf_counter()
                result = retriever._retrieve_infovqa_candidate_facts(
                    qid=qid,
                    query_vec=query_vec,
                    candidate_facts=candidate_facts,
                    selected_roots=list(selected_roots),
                    selected_tiles=list(selected_tiles),
                    candidate_strategy=variant,
                    k_ret=args.retrieved_facts_k,
                    path_reranking=False,
                    path_weights=(1.0, 0.0, 0.0),
                    normalization="raw",
                )
                fact_ranking_seconds = time.perf_counter() - ranking_started
                retrieved_paths = result["retrieved_paths"]
                candidate_fact_count = len(candidate_facts)
            elapsed_ms = (time.perf_counter() - started) * 1000
            docs = _retrieved_docs({"retrieved_paths": retrieved_paths})
            rows.append(
                {
                    "qid": qid,
                    "gold": gold[qid],
                    "retrieved_docs": docs,
                    "candidate_facts": candidate_fact_count,
                    "retrieval_time_ms": elapsed_ms,
                    "candidate_generation_time_seconds": candidate_generation_seconds,
                    "fact_ranking_time_seconds": fact_ranking_seconds,
                    "total_retrieval_time_seconds": elapsed_ms / 1000,
                    "selected_root_count": len(selected_roots),
                    "selected_tile_count": len(selected_tiles),
                }
            )
            if index == 1 or index % 50 == 0 or index == len(qids):
                print(f"{variant}: {index}/{len(qids)}")

        summary = {
            "variant": variant,
            "num_questions": len(rows),
            "root_k": args.root_k,
            "tile_k": args.tile_k,
            "entry_k": args.entry_k,
            "retrieved_facts_k": args.retrieved_facts_k,
            **_metrics(rows),
        }
        summaries[variant] = summary
        (output_dir / f"{variant}.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        with (output_dir / f"{variant}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")

    (output_dir / "summary.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )
    (output_dir / "summary_table.tex").write_text(
        _latex_table(summaries) + "\n" + _latex_commentary(summaries) + "\n",
        encoding="utf-8",
    )
    return summaries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    repo_root = Path(REPO_ROOT)
    parser.add_argument(
        "--qa-path",
        default=str(repo_root / "datasets" / "InfoVQA" / "QAs_test.json"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(
            repo_root
            / "algorithm_results"
            / "InfoPathRAG"
            / "InfoVQA"
            / "hierarchical_structure_ablation"
        ),
    )
    parser.add_argument("--root-k", type=int, default=50)
    parser.add_argument("--tile-k", type=int, default=50)
    parser.add_argument("--entry-k", type=int, default=50)
    parser.add_argument(
        "--retrieved-facts-k",
        type=int,
        default=30,
        help="Number of ranked facts retained per query for evaluation.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    summaries = run(parse_args())
    print(json.dumps(summaries, indent=2))
    print("\nLaTeX table:\n")
    print(_latex_table(summaries))
    print("\nLaTeX commentary:\n")
    print(_latex_commentary(summaries))
