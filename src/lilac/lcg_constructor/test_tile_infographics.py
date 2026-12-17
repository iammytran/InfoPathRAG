import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.lilac.lcg_constructor.tile_infographics import prepare_tiled_inputs


class PrepareTiledInputsTests(unittest.TestCase):
    def test_min_subcomponents_controls_tile_count(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            images_dir = root / "images"
            images_dir.mkdir()
            Image.new("RGB", (100, 400)).save(images_dir / "infographic.png")
            estimates_path = root / "estimates.json"
            estimates_path.write_text(
                json.dumps({"infographic": 8}), encoding="utf-8"
            )

            expected_counts = {2: 4, 8: 1, 1: 8}
            for min_subcomponents, expected_count in expected_counts.items():
                manifest = prepare_tiled_inputs(
                    images_dir,
                    root / f"tiles_{min_subcomponents}",
                    root / f"manifest_{min_subcomponents}.json",
                    estimated_components_path=estimates_path,
                    min_subcomponents=min_subcomponents,
                )
                self.assertEqual(
                    len(manifest["infographics"][0]["tiles"]), expected_count
                )


if __name__ == "__main__":
    unittest.main()
