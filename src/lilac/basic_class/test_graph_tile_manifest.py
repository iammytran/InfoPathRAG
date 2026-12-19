import json
import tempfile
import unittest
from pathlib import Path

from src.lilac.basic_class.graph import Graph


class TileManifestFactFormatTests(unittest.TestCase):
    def test_external_facts_support_list_and_object_formats(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            facts_dir = root / "facts"
            facts_dir.mkdir()
            manifest_path = root / "manifest.json"
            manifest = {
                "infographics": [
                    {
                        "original": {
                            "filename": str(root / "image.jpeg"),
                            "caption": "",
                        },
                        "tiles": [
                            {
                                "component_id": "i_1_t0000",
                                "filename": "tile.png",
                                "caption": "",
                                "facts": [],
                            }
                        ],
                    }
                ]
            }
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            for fact_data in (
                [{"fact": "a tile fact"}],
                {"facts": [{"fact": "a tile fact"}]},
            ):
                (facts_dir / "tile.json").write_text(
                    json.dumps(fact_data), encoding="utf-8"
                )
                graph = Graph(root, root, root, root)
                graph.load_tile_manifest(manifest_path, facts_directory=facts_dir)

                edges = graph.intra_document_edges["image.jpeg"]["i_1_t0000"]
                self.assertEqual(len(edges), 1)
                self.assertEqual(edges[0].get_id(), "i_1_t0000_f0000")


if __name__ == "__main__":
    unittest.main()
