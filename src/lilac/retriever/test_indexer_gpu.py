import unittest

import faiss
import torch

from src.lilac.retriever.indexer import Indexer


class IndexerGpuTests(unittest.TestCase):
    def _indexer_with_embeddings(self):
        indexer = Indexer()
        indexer._embeddings = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32
        )
        indexer._vector_dim = 2
        indexer._idx2target = {
            "0": ["image-a.jpeg", "i_1"],
            "1": ["image-b.jpeg", "i_1"],
        }
        return indexer

    def test_explicit_gpu_request_never_silently_uses_cpu(self):
        indexer = self._indexer_with_embeddings()
        gpu_count = faiss.get_num_gpus() if hasattr(faiss, "get_num_gpus") else 0
        gpu_supported = (
            torch.cuda.is_available()
            and gpu_count > 0
            and hasattr(faiss, "StandardGpuResources")
            and hasattr(faiss, "index_cpu_to_gpu")
        )

        if not gpu_supported:
            with self.assertRaisesRegex(
                RuntimeError,
                "CUDA|GPU FAISS support|GPU device discovery|available GPU",
            ):
                indexer.create_index(gpu_id=0)
            self.assertIsNone(indexer._faiss_index)
            return

        indexer.create_index(gpu_id=0)
        results = indexer.knn_search(torch.tensor([0.9, 0.1]), top_k=1)
        self.assertEqual(results[0]["target"], ["image-a.jpeg", "i_1"])

    def test_cpu_index_remains_available_by_default(self):
        indexer = self._indexer_with_embeddings()
        indexer.create_index()
        results = indexer.knn_search(torch.tensor([0.9, 0.1]), top_k=5)
        self.assertEqual(
            [result["target"] for result in results],
            [
                ["image-a.jpeg", "i_1"],
                ["image-b.jpeg", "i_1"],
            ],
        )

    def test_multi_gpu_shards_match_cpu_search(self):
        gpu_count = faiss.get_num_gpus() if hasattr(faiss, "get_num_gpus") else 0
        multi_gpu_supported = (
            torch.cuda.is_available()
            and gpu_count >= 2
            and hasattr(faiss, "GpuMultipleClonerOptions")
            and hasattr(faiss, "index_cpu_to_gpu_multiple_py")
        )
        if not multi_gpu_supported:
            self.skipTest("Multi-GPU FAISS is unavailable.")

        embeddings = torch.tensor(
            [[float(index), float(32 - index)] for index in range(1, 33)]
        )
        index_map = {
            str(index): [f"image-{index}.jpeg", "i_1"]
            for index in range(32)
        }
        cpu_indexer = self._indexer_with_embeddings()
        gpu_indexer = self._indexer_with_embeddings()
        for indexer in (cpu_indexer, gpu_indexer):
            indexer._embeddings = embeddings
            indexer._vector_dim = 2
            indexer._idx2target = index_map

        cpu_indexer.create_index()
        gpu_indexer.create_index(gpu_id=list(range(gpu_count)))

        query = torch.tensor([1.0, 0.0])
        cpu_results = cpu_indexer.knn_search(query, top_k=5)
        gpu_results = gpu_indexer.knn_search(query, top_k=5)
        self.assertEqual(
            [result["target"] for result in gpu_results],
            [result["target"] for result in cpu_results],
        )
        for gpu_result, cpu_result in zip(gpu_results, cpu_results):
            self.assertAlmostEqual(gpu_result["score"], cpu_result["score"], places=5)
        self.assertEqual(gpu_indexer._faiss_index.count(), gpu_count)
        self.assertTrue(
            all(
                gpu_indexer._faiss_index.at(index).ntotal > 0
                for index in range(gpu_count)
            )
        )


if __name__ == "__main__":
    unittest.main()
