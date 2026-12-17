import unittest
from unittest.mock import patch

from scripts import run_tile_maxtiles


class TileMaxTilesRunnerTests(unittest.TestCase):
    def test_defaults_to_isolated_full_max_tiles_run_with_estimates(self):
        with patch.object(run_tile_maxtiles.subprocess, "run") as run:
            run_tile_maxtiles.main(["--num-gpus", "2"])

        self.assertEqual(run.call_count, 5)
        for call, max_tiles in zip(run.call_args_list, (2, 4, 6, 8, 10)):
            command = call.args[0]
            self.assertIn("--max-tiles", command)
            self.assertEqual(command[command.index("--max-tiles") + 1], str(max_tiles))
            self.assertIn("--min-subcomponents", command)
            self.assertEqual(
                command[command.index("--min-subcomponents") + 1], "4"
            )
            self.assertIn(
                f"tile_minsubcomponents_4_max_tiles_{max_tiles}_estimated_full_batch",
                command,
            )
            estimates_index = command.index("--estimated-components")
            self.assertEqual(
                command[estimates_index + 1],
                str(
                    (
                        run_tile_maxtiles.REPO_ROOT
                        / "debug"
                        / "estimated_components.json"
                    ).resolve()
                ),
            )
            self.assertIn("--retrieval-suffix", command)
            self.assertEqual(
                command[command.index("--retrieval-suffix") + 1],
                "weights_1-1-1",
            )
            weights_index = command.index("--retrieval-weights")
            self.assertEqual(
                command[weights_index + 1 : weights_index + 4],
                [str(1 / 3)] * 3,
            )
            self.assertTrue(call.kwargs["check"])

    def test_run_tag_uses_a_separate_variant_folder(self):
        with patch.object(run_tile_maxtiles.subprocess, "run") as run:
            run_tile_maxtiles.main(
                ["--max-tiles", "4", "--run-tag", "fresh", "--num-gpus", "2"]
            )

        command = run.call_args.args[0]
        self.assertIn(
            "tile_minsubcomponents_4_max_tiles_4_fresh",
            command,
        )
        self.assertTrue(run.call_args.kwargs["check"])


if __name__ == "__main__":
    unittest.main()
