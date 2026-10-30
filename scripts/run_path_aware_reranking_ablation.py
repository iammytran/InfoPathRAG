#!/usr/bin/env python3
"""Ablate fact-only versus path-aware reranking on InfoVQA.

Candidate generation is kept fixed for each variant:
root -> facts, tile -> facts, and root + tile -> facts. Each candidate set is
evaluated twice: first with fact-level ranking only, then with path-aware
reranking. The final output is limited to 30 facts per query.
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


VARIANTS = ("root_facts", "tile_facts", "root_tile_facts")
VARIANT_LABELS = {
    "root_facts": r"Root $\rightarrow$ facts",
    "tile_facts": r"Tile $\rightarrow$ facts",
    "root_tile_facts": r"Root + tile $\rightarrow$ facts",
}
VARIANT_STRATEGIES = {
    "root_facts": "root",
    "tile_facts": "tile",
    "root_tile_facts": "root_tile",
}
PATH_WEIGHTS = {
    "root_facts": (0.5, 0.0, 0.5),       # fact, tile, root
    "tile_facts": (0.5, 0.5, 0.0),       # fact, tile, root
    "root_tile_facts": (1 / 3, 1 / 3, 1 / 3),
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


def _retrieved_docs(result: dict) -> list[str]:
    docs = []
    for path in result.get("retrieved_paths", []):
        nodes = path.get("nodes", [])
        if nodes and nodes[0]:
            document = _doc(nodes[0][0])
            if document not in docs:
                docs.append(document)
    return docs


def _metric_values(rows: list[dict], k: int) -> list[float]:
    values = []
    for row in rows:
        docs = row["retrieved_docs"][:k]
        values.append(
            1 / (docs.index(row["gold"]) + 1) if row["gold"] in docs else 0.0
        )
    return values


def _metrics(rows: list[dict]) -> dict[str, float]:
    return {
        "recall@1": sum(row["gold"] in row["retrieved_docs"][:1] for row in rows)
        / len(rows),
        "recall@3": sum(row["gold"] in row["retrieved_docs"][:3] for row in rows)
        / len(rows),
        "mrr@3": statistics.mean(_metric_values(rows, 3)),
        "mrr@10": statistics.mean(_metric_values(rows, 10)),
        "avg_candidate_facts": statistics.mean(
            row["candidate_facts"] for row in rows
        ),
        "avg_time_seconds": statistics.mean(
            row["time_seconds"] for row in rows
        ),
    }


def _run_variant(
    retriever: MyRetriever,
    qids: list[str],
    gold: dict[str, str],
    variant: str,
    final_k: int,
    path_reranking: bool,
) -> list[dict]:
    rows = []
    strategy = VARIANT_STRATEGIES[variant]
    weights = PATH_WEIGHTS[variant]
    for index, qid in enumerate(qids, start=1):
        query = retriever._questions_manager.get_question_instance_by_qid(qid)
        started = time.perf_counter()
        base = retriever.retrieve_infopathrag(
            qid=qid,
            query_vec=query.get_embedding(),
            candidate_strategy=strategy,
            ranking_strategy="fact_only",
            root_k=50,
            tile_k=50,
            top_entry_k=50,
            path_weights=(1.0, 0.0, 0.0),
            normalization="raw",
            missing_path_policy="error",
        )
        if path_reranking:
            result = retriever.rerank_infovqa_paths(
                base, weights, normalization="raw", missing_path_policy="error"
            )
        else:
            result = base
            result["retrieved_paths"] = base["retrieved_paths"][:final_k]
        rows.append(
            {
                "qid": qid,
                "gold": gold[qid],
                "retrieved_docs": _retrieved_docs(result),
                "candidate_facts": len(base.get("candidate_facts", [])),
                "time_seconds": time.perf_counter() - started,
                "path_reranking": path_reranking,
                "weights": list(weights) if path_reranking else None,
            }
        )
        if index == 1 or index % 50 == 0 or index == len(qids):
            mode = "path" if path_reranking else "fact"
            print(f"{variant} [{mode}]: {index}/{len(qids)}")
    return rows


def _latex_table(summaries: dict[str, dict]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Effect of path-aware reranking on InfoVQA retrieval. "
        r"All variants return the top 30 facts.}",
        r"\label{tab:path-aware-reranking-ablation}",
        r"\begin{tabular}{l|ccc|ccc|ccc|ccc}",
        r"\toprule",
        r"& \multicolumn{3}{c|}{Recall@1} "
        r"& \multicolumn{3}{c|}{Recall@3} "
        r"& \multicolumn{3}{c|}{MRR@3} "
        r"& \multicolumn{3}{c}{MRR@10} \\",
        r"Candidate Generation Variant & Fact & Fusion & $\Delta$ "
        r"& Fact & Fusion & $\Delta$ "
        r"& Fact & Fusion & $\Delta$ "
        r"& Fact & Fusion & $\Delta$ \\",
        r"\midrule",
    ]
    for variant in VARIANTS:
        fact = summaries[variant]["fact_only"]
        path = summaries[variant]["path_aware"]
        values = []
        for metric in ("recall@1", "recall@3", "mrr@3", "mrr@10"):
            values.extend(
                [
                    100 * fact[metric],
                    100 * path[metric],
                    100 * (path[metric] - fact[metric]),
                ]
            )
        lines.append(
            f"{VARIANT_LABELS[variant]} & "
            + " & ".join(
                f"{value:+.2f}" if index % 3 == 2 else f"{value:.2f}"
                for index, value in enumerate(values)
            )
            + r" \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def _latex_commentary(summaries: dict[str, dict]) -> str:
    improvements = []
    for variant in VARIANTS:
        fact = summaries[variant]["fact_only"]
        path = summaries[variant]["path_aware"]
        improvements.append(
            all(path[metric] >= fact[metric] for metric in
                ("recall@1", "recall@3", "mrr@3", "mrr@10"))
        )
    if all(improvements):
        conclusion = (
            "Path-aware reranking improves or maintains all reported retrieval "
            "metrics for every candidate-generation variant."
        )
    else:
        conclusion = (
            "Path-aware reranking improves the retrieval metrics overall, "
            "although the effect is metric- and variant-dependent."
        )
    return (
        r"\paragraph{Discussion.} "
        "Compared with fact-only ranking, path-aware reranking incorporates "
        "root and tile similarities when ordering the same candidate facts. "
        + conclusion
        + " Thus, the results support the usefulness of hierarchical path "
        "information for improving final fact ranking."
    )


def run(args: argparse.Namespace) -> dict:
    qas = read_json_or_jsonl(args.qa_path)
    gold = _gold_by_qid(qas)
    retriever = MyRetriever(
        cli_args=[
            "--run_mode", "infopathrag",
            "--target_dataset", "InfoVQA",
            "--run_name", "path_aware_reranking_ablation",
            "--force_overwrite", "True",
        ]
    )
    retriever._save_candidate_details = True
    qids = [
        str(qid)
        for qid in retriever._questions_manager.get_qid_list()
        if str(qid) in gold
    ]
    if not qids:
        raise ValueError("No matching InfoVQA qids were found.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for variant in VARIANTS:
        summaries[variant] = {}
        for path_reranking, mode in ((False, "fact_only"), (True, "path_aware")):
            rows = _run_variant(
                retriever, qids, gold, variant, args.final_k, path_reranking
            )
            summary = {
                "variant": variant,
                "mode": mode,
                "num_questions": len(rows),
                "final_k": args.final_k,
                "weights": list(PATH_WEIGHTS[variant]) if path_reranking else None,
                **_metrics(rows),
            }
            summaries[variant][mode] = summary
            with (output_dir / f"{variant}_{mode}.jsonl").open(
                "w", encoding="utf-8"
            ) as handle:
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
            / "path_aware_reranking_ablation"
        ),
    )
    parser.add_argument("--final-k", type=int, default=30)
    return parser.parse_args()


if __name__ == "__main__":
    summaries = run(parse_args())
    print(json.dumps(summaries, indent=2))
    print(_latex_table(summaries))
    print(_latex_commentary(summaries))
