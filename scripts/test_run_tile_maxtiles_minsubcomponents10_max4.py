import unittest
from unittest.mock import patch

from scripts import run_tile_maxtiles_minsubcomponents10_max4


class TileMaxTilesMinSubcomponents10Max4Tests(unittest.TestCase):
    def test_runs_the_requested_variant(self):
        with patch.object(
            run_tile_maxtiles_minsubcomponents10_max4.run_tile_maxtiles,
            "main",
        ) as run:
            run_tile_maxtiles_minsubcomponents10_max4.main([])

        run.assert_called_once_with(
            [
                "--min-subcomponents",
                "10",
                "--max-tiles",
                "4",
            ]
        )


if __name__ == "__main__":
    unittest.main()
