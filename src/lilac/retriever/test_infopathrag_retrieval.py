import unittest

from src.lilac.retriever.my_retriever import MyRetriever


class InfoPathRAGCandidateLookupTests(unittest.TestCase):
    def test_reverse_candidate_maps_match_path_scan(self):
        fact_to_parent = {
            ("image-a.jpeg", "i_1_t1_f1"): [
                (("image-a.jpeg", "i_1"), ("image-a.jpeg", "i_1_t1")),
                (("image-b.jpeg", "i_1"), ("image-b.jpeg", "i_1_t2")),
            ],
            ("image-a.jpeg", "i_1_t1_f2"): [
                (("image-a.jpeg", "i_1"), ("image-a.jpeg", "i_1_t1")),
            ],
            ("image-b.jpeg", "i_1_t2_f1"): [
                (("image-b.jpeg", "i_1"), ("image-b.jpeg", "i_1_t2")),
            ],
        }
        root_to_facts = {}
        tile_to_facts = {}
        for fact, paths in fact_to_parent.items():
            for root, tile in paths:
                root_to_facts.setdefault(root, set()).add(fact)
                tile_to_facts.setdefault(tile, set()).add(fact)

        selected_roots = {("image-a.jpeg", "i_1")}
        selected_tiles = {("image-b.jpeg", "i_1_t2")}
        for strategy in ("root", "tile", "root_tile"):
            expected = {
                fact
                for fact, paths in fact_to_parent.items()
                if any(
                    (
                        root in selected_roots
                        if strategy == "root"
                        else tile in selected_tiles
                        if strategy == "tile"
                        else root in selected_roots or tile in selected_tiles
                    )
                    for root, tile in paths
                )
            }
            actual = MyRetriever._candidate_facts_from_selected_nodes(
                strategy,
                selected_roots,
                selected_tiles,
                root_to_facts,
                tile_to_facts,
            )
            self.assertEqual(actual, expected)


class InfoPathRAGPathRerankingTests(unittest.TestCase):
    def test_rerank_can_return_more_than_cached_top_paths(self):
        retriever = MyRetriever.__new__(MyRetriever)
        candidates = [
            {
                "fact_id": ["image-a.jpeg", "i_1_t1_f1"],
                "tile_id": ["image-a.jpeg", "i_1_t1"],
                "root_id": ["image-a.jpeg", "i_1"],
                "fact_score": 0.9,
                "tile_score": 0.2,
                "root_score": 0.3,
            },
            {
                "fact_id": ["image-b.jpeg", "i_1_t1_f1"],
                "tile_id": ["image-b.jpeg", "i_1_t1"],
                "root_id": ["image-b.jpeg", "i_1"],
                "fact_score": 0.8,
                "tile_score": 0.2,
                "root_score": 0.3,
            },
        ]
        result = retriever.rerank_infovqa_paths(
            {
                "candidate_paths": candidates,
                "retrieved_paths": [{}],
            },
            path_weights=(1.0, 0.0, 0.0),
            k_ret=len(candidates),
        )

        self.assertEqual(len(result["retrieved_paths"]), 2)
        self.assertEqual(
            [path["nodes"][0][0] for path in result["retrieved_paths"]],
            ["image-a.jpeg", "image-b.jpeg"],
        )


if __name__ == "__main__":
    unittest.main()
