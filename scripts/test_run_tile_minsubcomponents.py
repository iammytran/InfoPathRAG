import contextlib
import io
import json
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import run_tile_minsubcomponents as runner
from src.utils import utils


class TileMinSubcomponentsRunnerTests(unittest.TestCase):
    def test_explicit_variant_name_keeps_outputs_separate(self):
        baseline = runner._variant_paths(4)
        max_tiles_variant = runner._variant_paths(
            4, "tile_minsubcomponents_4_max_tiles_1"
        )

        self.assertEqual(baseline[1].name, "tile_minsubcomponents_4")
        self.assertNotEqual(baseline[1], max_tiles_variant[1])
        self.assertEqual(
            max_tiles_variant[2].name,
            "tile_minsubcomponents_4_max_tiles_1",
        )

    def test_retrieval_only_cache_changes_reuse_completed_upstream_steps(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            cache_path = Path(temporary_directory) / "run_cache.json"
            previous_spec = {
                "max_tiles": 4,
                "retrieval": {
                    "root_k": 2,
                    "tile_k": 2,
                    "top_entry_k": 4,
                    "path_weights": [0.5, 0.5, 0.0],
                },
            }
            cache_path.write_text(
                json.dumps(
                    {
                        "spec": previous_spec,
                        "retrieval_complete": True,
                        "steps": {"embedding": {"status": "completed"}},
                    }
                ),
                encoding="utf-8",
            )
            updated_spec = {
                **previous_spec,
                "retrieval": {
                    **previous_spec["retrieval"],
                    "path_weights": [1 / 3, 1 / 3, 1 / 3],
                },
            }

            cache = runner._load_or_create_cache(cache_path, updated_spec, False)

            self.assertEqual(cache["spec"], updated_spec)
            self.assertFalse(cache["retrieval_complete"])
            self.assertEqual(cache["steps"]["embedding"]["status"], "completed")

    def test_worker_stages_use_their_own_environments_and_write_logs(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            variant_dir = root / "variant"
            variant_dir.mkdir()
            retrieval_dir = root / "retrieval"
            model_dirs = {"qwen": root / "qwen", "embed": root / "embed"}
            for model_dir in model_dirs.values():
                model_dir.mkdir()
            (variant_dir / "run_cache.json").write_text(
                json.dumps({"spec": {}, "steps": {}}), encoding="utf-8"
            )
            args = SimpleNamespace(
                estimated_components=root / "estimates.json",
                max_tiles=4,
                overlap=0,
                num_gpus=8,
                generate_image_summaries=False,
                generate_tile_summaries=False,
            )

            class FakeProcess:
                def __init__(self):
                    self.stdout = iter(("worker output\n",))

                def wait(self):
                    return 0

            expected_environments = {
                "qwen": "lilac-qwen",
                "embed": "lilac-mmembed",
                "retrieve": "lilac-baseline-faissgpu",
            }
            with (
                patch.object(
                    runner,
                    "_variant_paths",
                    return_value=(root, variant_dir, retrieval_dir),
                ),
                patch.object(runner, "LOCAL_MODEL_DIRS", model_dirs),
                patch.dict(runner.os.environ, {"CONDA_EXE": "/mock/conda"}),
                patch.object(
                    runner.subprocess,
                    "Popen",
                    side_effect=lambda *args, **kwargs: FakeProcess(),
                ) as popen,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                for stage, environment in expected_environments.items():
                    runner._run_conda_worker(args, 2, stage)
                    command = popen.call_args.args[0]
                    self.assertIn(environment, command)
                    self.assertEqual(
                        command[command.index("--worker-stage") + 1], stage
                    )
                    self.assertEqual(
                        command[
                            command.index("--retrieval-weights") + 1 :
                            command.index("--retrieval-weights") + 4
                        ],
                        [str(weight) for weight in runner.RETRIEVAL_WEIGHTS],
                    )
                    worker_env = popen.call_args.kwargs["env"]
                    if stage in {"qwen", "embed"}:
                        self.assertEqual(worker_env["HF_HUB_OFFLINE"], "1")
                        self.assertEqual(worker_env["TRANSFORMERS_OFFLINE"], "1")
                    log_path = variant_dir / "logs" / f"{stage}.log"
                    self.assertIn("worker output", log_path.read_text(encoding="utf-8"))

            cache = json.loads(
                (variant_dir / "run_cache.json").read_text(encoding="utf-8")
            )
            for stage in expected_environments:
                self.assertEqual(
                    cache["steps"][f"environment_{stage}"]["status"],
                    "completed",
                )

    def test_retrieval_stage_configures_weights_and_top_k(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            variant_dir = root / "tile_minsubcomponents_2"
            variant_dir.mkdir()
            retrieval_dir = root / "retrieval"
            (variant_dir / "run_cache.json").write_text(
                json.dumps({"spec": {}, "steps": {}}), encoding="utf-8"
            )
            captured = {}

            class FakeRetriever:
                def __init__(self, config_path, cli_args):
                    captured["config"] = json.loads(
                        Path(config_path).read_text(encoding="utf-8")
                    )

                @staticmethod
                def run():
                    return None

            base_config = {
                "parameters": {},
                "top_level_embeddings": {"text": "text", "table": "table", "image": "image"},
                "low_level_embeddings": {
                    "text": "text",
                    "table": "table_segment",
                    "image": "subimage",
                },
            }
            fake_retriever_module = types.ModuleType(
                "src.lilac.retriever.my_retriever"
            )
            fake_retriever_module.MyRetriever = FakeRetriever
            fake_config_module = types.ModuleType(
                "src.lilac.retriever.retriever"
            )
            fake_config_module.RUN_CONFIG_PATH = "unused.yaml"
            fake_yaml_module = types.ModuleType("yaml")
            fake_yaml_module.safe_dump = lambda config, sort_keys=False: json.dumps(config)

            with (
                patch.object(
                    runner,
                    "_variant_paths",
                    return_value=(root, variant_dir, retrieval_dir),
                ),
                patch.object(utils, "read_yaml", return_value=base_config),
                patch.dict(
                    "sys.modules",
                    {
                        "src.lilac.retriever.my_retriever": fake_retriever_module,
                        "src.lilac.retriever.retriever": fake_config_module,
                        "yaml": fake_yaml_module,
                    },
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                runner._run_retrieval_stage(
                    SimpleNamespace(
                        num_gpus=8,
                        retrieval_weights=[1 / 3, 1 / 3, 1 / 3],
                        retrieval_suffix="weights_1-1-1",
                    ),
                    min_subcomponents=2,
                )

            params = captured["config"]["parameters"]
            self.assertEqual(params["root_k"], 2)
            self.assertEqual(params["tile_k"], 2)
            self.assertEqual(params["top_entry_k"], 4)
            self.assertEqual(params["path_weights"], [1 / 3, 1 / 3, 1 / 3])
            self.assertEqual(
                captured["config"]["run_name"],
                "tile_minsubcomponents_2_weights_1-1-1",
            )


if __name__ == "__main__":
    unittest.main()
