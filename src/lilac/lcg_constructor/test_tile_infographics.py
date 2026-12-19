import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src.lilac.lcg_constructor import tile_infographics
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

    def test_estimate_with_repository_relative_image_path_is_used(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            images_dir = root / "datasets" / "InfoVQA" / "image_components" / "test"
            images_dir.mkdir(parents=True)
            Image.new("RGB", (100, 400)).save(images_dir / "infographic.png")
            estimates_path = root / "estimates.json"
            estimates_path.write_text(
                json.dumps(
                    {
                        "datasets/InfoVQA/image_components/test/infographic.png": 8
                    }
                ),
                encoding="utf-8",
            )

            with patch.object(tile_infographics, "REPO_ROOT", str(root)):
                manifest = prepare_tiled_inputs(
                    images_dir,
                    root / "tiles",
                    root / "manifest.json",
                    max_tiles=2,
                    min_subcomponents=2,
                    estimated_components_path=estimates_path,
                )

            infographic = manifest["infographics"][0]
            self.assertEqual(infographic["estimated_components"], 8)
            self.assertEqual(len(infographic["tiles"]), 4)

    def test_missing_estimate_fails_instead_of_using_max_tiles(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            images_dir = root / "images"
            images_dir.mkdir()
            Image.new("RGB", (100, 400)).save(images_dir / "infographic.png")
            estimates_path = root / "estimates.json"
            estimates_path.write_text(json.dumps({}), encoding="utf-8")

            with self.assertRaisesRegex(
                ValueError, "No estimated component count found"
            ):
                prepare_tiled_inputs(
                    images_dir,
                    root / "tiles",
                    root / "manifest.json",
                    estimated_components_path=estimates_path,
                )


if __name__ == "__main__":
    unittest.main()
