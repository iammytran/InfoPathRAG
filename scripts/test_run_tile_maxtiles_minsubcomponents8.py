import unittest
from unittest.mock import patch

from scripts import run_tile_maxtiles_minsubcomponents8


class TileMaxTilesMinSubcomponents8Tests(unittest.TestCase):
    def test_runs_all_requested_tile_caps_with_min_subcomponents_8(self):
        with patch.object(
            run_tile_maxtiles_minsubcomponents8.run_tile_maxtiles, "main"
        ) as run:
            run_tile_maxtiles_minsubcomponents8.main([])

        run.assert_called_once_with(
            [
                "--min-subcomponents",
                "8",
                "--max-tiles",
                "2",
                "4",
                "6",
                "8",
                "10",
            ]
        )


if __name__ == "__main__":
    unittest.main()
