import unittest

from src.reranker import CallableReranker, IdentityReranker, rerank


class RerankerTests(unittest.TestCase):
    def setUp(self):
        self.candidates = [
            {"chunkId": "c1", "content": "奖学金规定", "score": 0.8, "retrievalSources": ["vector"]},
            {"chunkId": "c2", "content": "转专业申请流程", "score": 0.7, "retrievalSources": ["vector", "bm25"]},
        ]

    def test_identity_reranker_preserves_original_order_and_scores(self):
        result = rerank("问题", self.candidates, IdentityReranker(), top_k=2)
        self.assertEqual([item["chunkId"] for item in result], ["c1", "c2"])
        self.assertEqual(result[0]["originalRank"], 1)
        self.assertEqual(result[0]["score"], 0.8)

    def test_callable_reranker_can_change_order_without_losing_provenance(self):
        reranker = CallableReranker(lambda query, content: 1.0 if "转专业" in content else 0.1)
        result = rerank("转专业", self.candidates, reranker, top_k=1)
        self.assertEqual(result[0]["chunkId"], "c2")
        self.assertEqual(result[0]["originalRank"], 2)
        self.assertEqual(result[0]["retrievalSources"], ["vector", "bm25"])
        self.assertEqual(result[0]["rerankScore"], 1.0)


if __name__ == "__main__":
    unittest.main()
