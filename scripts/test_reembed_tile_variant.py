import json
import tempfile
import unittest
from pathlib import Path

import torch

from scripts.reembed_tile_variant import (
    CORPORA,
    _validate_output_dir,
    _verify_embeddings,
)


class VerifyReembeddedCorporaTests(unittest.TestCase):
    def test_allows_an_empty_directory_left_by_a_failed_attempt(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            _validate_output_dir(Path(temporary_directory) / "empty")

    def test_refuses_to_reuse_a_nonempty_directory(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "existing"
            output_dir.mkdir()
            (output_dir / "image.pt").touch()

            with self.assertRaisesRegex(ValueError, "non-empty output directory"):
                _validate_output_dir(output_dir)

    def _write_fixture(self, root: Path, zero_corpus: str | None = None):
        serialization_dir = root / "serializations"
        embedding_dir = root / "MM-Embed"
        serialization_dir.mkdir()
        embedding_dir.mkdir()

        for name, serialization_name in CORPORA.items():
            (serialization_dir / serialization_name).write_text(
                json.dumps([{"id": [name]}]), encoding="utf-8"
            )
            (embedding_dir / f"{name}.json").write_text(
                json.dumps({"0": [name]}), encoding="utf-8"
            )
            vector = torch.zeros(1, 4096) if name == zero_corpus else torch.ones(1, 4096)
            torch.save(vector, embedding_dir / f"{name}.pt")

        return embedding_dir, serialization_dir

    def test_accepts_nonzero_root_tile_and_fact_vectors(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            embedding_dir, serialization_dir = self._write_fixture(
                Path(temporary_directory)
            )

            _verify_embeddings(embedding_dir, serialization_dir)

    def test_rejects_zero_vectors(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            embedding_dir, serialization_dir = self._write_fixture(
                Path(temporary_directory), zero_corpus="image"
            )

            with self.assertRaisesRegex(ValueError, "image: found 1 zero vectors"):
                _verify_embeddings(embedding_dir, serialization_dir)


if __name__ == "__main__":
    unittest.main()
