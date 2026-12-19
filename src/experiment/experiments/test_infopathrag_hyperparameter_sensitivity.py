import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.experiment.experiments.infopathrag_ablation import _summary
from src.experiment.experiments.infopathrag_hyperparameter_sensitivity import (
    TOP_K_VALUES,
    _make_retriever,
    _resume_topk_results,
    _topk_configurations,
    _weight_configurations,
    _write_csv,
)
from src.utils.utils import REPO_ROOT


class HyperparameterSensitivityTests(unittest.TestCase):
    def test_single_topk_configuration_returns_only_requested_values(self):
        self.assertEqual(
            _topk_configurations((2, 2, 2)),
            [("r2_t2_e2", 2, 2, 2)],
        )

    def test_default_topk_grid_covers_all_three_parameters(self):
        configurations = _topk_configurations()

        self.assertEqual(len(configurations), len(TOP_K_VALUES) ** 3)
        self.assertIn(("r2_t2_e4", 2, 2, 4), configurations)
        self.assertIn(("r512_t512_e512", 512, 512, 512), configurations)

    def test_custom_retriever_config_is_used_with_isolated_run_name(self):
        config_path = Path("/tmp/grid-retriever-config.yaml")
        with patch(
            "src.experiment.experiments.infopathrag_hyperparameter_sensitivity.MyRetriever"
        ) as retriever:
            _make_retriever(2, 2, 30, config_path)

        kwargs = retriever.call_args.kwargs
        self.assertEqual(kwargs["config_path"], str(config_path))
        self.assertIn("--run_name", kwargs["cli_args"])
        run_name_index = kwargs["cli_args"].index("--run_name")
        self.assertTrue(
            kwargs["cli_args"][run_name_index + 1].startswith(
                "infopathrag_topk_grid_"
            )
        )

    def test_weight_grid_has_all_66_tenth_step_combinations(self):
        configurations = _weight_configurations()
        weights = [configuration[1] for configuration in configurations]

        self.assertEqual(len(configurations), 66)
        self.assertEqual(len(set(weights)), 66)
        for weight_set in weights:
            self.assertAlmostEqual(sum(weight_set), 1.0)
            self.assertTrue(all(0.0 <= weight <= 1.0 for weight in weight_set))
            self.assertTrue(
                all(
                    abs(weight * 10 - round(weight * 10)) < 1e-8
                    for weight in weight_set
                )
            )

    def test_resume_recovers_completed_configurations_from_log(self):
        configurations = [
            ("r2_t2_e2", 2, 2, 2),
            ("r2_t2_e4", 2, 2, 4),
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "run.log"
            log_path.write_text(
                "2026-01-01 INFO Completed top-k configuration=1/2 "
                "name=r2_t2_e2 root_k=2 tile_k=2 top_entry_k=2 "
                "final_k=30 normalization=raw Recall@1=0.812500 "
                "MRR@3=0.812000\n"
                "2026-01-01 INFO Starting top-k configuration=2/2 "
                "name=r2_t2_e4 root_k=2 tile_k=2 top_entry_k=4 "
                "final_k=30 normalization=raw\n",
                encoding="utf-8",
            )

            results = _resume_topk_results(
                configurations,
                ("raw",),
                30,
                Path(temp_dir) / "missing.csv",
                log_path,
            )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["configuration"], "r2_t2_e2")
        self.assertAlmostEqual(results[0]["Recall@1"], 0.8125)
        self.assertTrue(results[0]["recovered_from_log"])

    def test_resume_prefers_checkpoint_metrics_over_rounded_log(self):
        configurations = [("r2_t2_e2", 2, 2, 2)]
        checkpoint_row = {
            "configuration": "r2_t2_e2",
            "normalization": "raw",
            "top_k": [2, 2, 2, 30],
            "Recall@1": 0.812345678,
            "MRR@3": 0.712345678,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "summary.csv"
            _write_csv([checkpoint_row], checkpoint_path)

            results = _resume_topk_results(
                configurations,
                ("raw",),
                30,
                checkpoint_path,
                Path(temp_dir) / "missing.log",
            )

        self.assertEqual(results[0]["Recall@1"], 0.812345678)

    def test_recall_at_one_uses_first_result_and_labeled_queries(self):
        logs = [
            {
                "infographic_correct": "doc-a",
                "retrieved_infographics": ["doc-a", "doc-b"],
                "num_candidate_facts": 3,
                "retrieval_time_ms": 1.0,
                "reranking_time_ms": 1.0,
            },
            {
                "infographic_correct": "doc-b",
                "retrieved_infographics": ["doc-a", "doc-b"],
                "num_candidate_facts": 2,
                "retrieval_time_ms": 1.0,
                "reranking_time_ms": 1.0,
            },
            {
                "infographic_correct": "doc-c",
                "retrieved_infographics": [],
                "num_candidate_facts": 0,
                "retrieval_time_ms": 1.0,
                "reranking_time_ms": 1.0,
            },
            {
                "infographic_correct": None,
                "retrieved_infographics": ["doc-d"],
                "num_candidate_facts": 1,
                "retrieval_time_ms": 1.0,
                "reranking_time_ms": 1.0,
            },
        ]

        result = _summary(
            "root_tile_facts",
            logs,
            weights=(1 / 3, 1 / 3, 1 / 3),
            normalization="raw",
        )

        self.assertEqual(result["num_labeled_queries"], 3)
        self.assertAlmostEqual(result["Recall@1"], 1 / 3)

    def test_real_info_vqa_recall_at_one_matches_run_jsonl(self):
        root = Path(REPO_ROOT)
        qa_path = root / "datasets/InfoVQA/QAs_test.json"
        result_dir = (
            root
            / "algorithm_results/InfoPathRAG/InfoVQA/"
            "topk_grid_search_single_r2_t2_e2/topk"
        )
        per_query_path = result_dir / "raw/r2_t2_e2/path_reranking_per_query.jsonl"
        summary_path = result_dir / "summary.csv"
        missing_paths = [
            path
            for path in (qa_path, per_query_path, summary_path)
            if not path.is_file()
        ]
        if missing_paths:
            self.skipTest(f"Run the single top-k experiment first: {missing_paths}")

        qas = json.loads(qa_path.read_text(encoding="utf-8"))
        gold_by_qid = {}
        for item in qas:
            qid = item.get("qid", item.get("questionId"))
            evidences = item.get("evidences") or []
            gold_image = next(
                (
                    evidence.get("gold_image")
                    for evidence in evidences
                    if evidence.get("gold_image") is not None
                ),
                item.get("image_local_name"),
            )
            if qid is not None and gold_image is not None:
                gold_by_qid[str(qid)] = Path(str(gold_image)).stem

        with per_query_path.open(encoding="utf-8") as jsonl_file:
            rows = [json.loads(line) for line in jsonl_file if line.strip()]
        self.assertEqual({row["qid"] for row in rows}, set(gold_by_qid))

        for row in rows:
            self.assertEqual(row["infographic_correct"], gold_by_qid[row["qid"]])

        labeled = [
            row for row in rows
            if gold_by_qid.get(row["qid"]) is not None
        ]
        hits_at_1 = sum(
            bool(row["retrieved_infographics"])
            and row["retrieved_infographics"][0] == gold_by_qid[row["qid"]]
            for row in labeled
        )
        expected_recall_at_1 = hits_at_1 / len(labeled) if labeled else 0.0
        calculated = _summary("root_tile_facts", rows)
        self.assertAlmostEqual(
            calculated["Recall@1"],
            expected_recall_at_1,
        )

        with summary_path.open(encoding="utf-8-sig", newline="") as csv_file:
            summary_row = next(
                row for row in csv.DictReader(csv_file)
                if row["configuration"] == "r2_t2_e2"
            )
        self.assertAlmostEqual(
            float(summary_row["Recall@1"]),
            expected_recall_at_1,
        )


if __name__ == "__main__":
    unittest.main()
