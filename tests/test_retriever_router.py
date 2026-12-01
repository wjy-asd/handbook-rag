import unittest

from src.retriever_router import RetrieverModeError, RetrieverRouter, V2VectorRetriever
from src.reranker import CallableReranker


class RetrieverRouterTests(unittest.TestCase):
    def setUp(self):
        self.vector = lambda query, top_k: [{"chunkId": "v1", "content": "vector"}]
        self.hybrid = lambda query, top_k: [
            {"chunkId": "h1", "content": "low"},
            {"chunkId": "h2", "content": "high"},
        ]

    def test_vector_mode_is_default_and_switchable(self):
        router = RetrieverRouter(self.vector, self.hybrid)
        self.assertEqual(router.retrieve("q")[0]["chunkId"], "v1")
        router.set_mode("hybrid")
        self.assertEqual(len(router.retrieve("q")), 2)

    def test_reranker_mode_preserves_explicit_candidate_pipeline(self):
        reranker = CallableReranker(lambda query, content: 1.0 if content == "high" else 0.0)
        router = RetrieverRouter(self.vector, self.hybrid, reranker, mode="hybrid_reranker", candidate_k=12)
        self.assertEqual(router.retrieve("q", top_k=1)[0]["chunkId"], "h2")

    def test_reranker_uses_wider_candidate_pool_than_final_top_k(self):
        seen = []
        def hybrid(query, top_k):
            seen.append(top_k)
            return [{"chunkId": f"h{i}", "content": str(i)} for i in range(top_k)]
        reranker = CallableReranker(lambda query, content: float(content) / 11.0)
        router = RetrieverRouter(self.vector, hybrid, reranker, mode="hybrid_reranker", candidate_k=12)
        result = router.retrieve("q", top_k=3)
        self.assertEqual(seen, [12])
        self.assertEqual([item["chunkId"] for item in result], ["h11", "h10", "h9"])

    def test_navigation_candidate_is_filtered_before_expensive_reranker(self):
        scored = []
        def hybrid(query, top_k):
            return [
                {"chunkId": "nav", "content": "第一章", "metadata": {"heading": "第一章"}},
                {"chunkId": "body", "content": "学校规定申请条件为完成必修课程。", "metadata": {}},
            ]
        reranker = CallableReranker(
            lambda query, content: scored.append(content) or (1.0 if content == "第一章" else 0.5)
        )
        router = RetrieverRouter(
            self.vector, hybrid, reranker, mode="hybrid_reranker", candidate_k=12
        )
        result = router.retrieve("申请条件", top_k=2)
        self.assertEqual([item["chunkId"] for item in result], ["body"])
        self.assertEqual(scored, ["学校规定申请条件为完成必修课程。"])

    def test_missing_backend_is_rejected(self):
        with self.assertRaises(RetrieverModeError):
            RetrieverRouter(self.vector, mode="hybrid")
        with self.assertRaises(RetrieverModeError):
            RetrieverRouter(self.vector, self.hybrid, mode="hybrid_reranker")

    def test_v2_vector_adapter_uses_common_retriever_shape(self):
        class Store:
            def query_results(self, vector, top_k):
                return [{"chunkId": "c1", "content": "内容", "metadata": {}, "distance": 0.2}]

        class Embedder:
            def embed_query(self, query):
                return [0.1, 0.2]

        result = V2VectorRetriever(Store(), Embedder()).retrieve("问题", top_k=1)
        self.assertEqual(result[0]["chunkId"], "c1")
        self.assertEqual(result[0]["score"], -0.2)

    def test_requested_mode_aliases_are_supported(self):
        reranker = CallableReranker(lambda query, content: 1.0)
        router = RetrieverRouter(self.vector, self.hybrid, reranker, mode="vector_only")
        self.assertEqual(router.mode, "vector")
        router.set_mode("hybrid_rerank")
        self.assertEqual(router.mode, "hybrid_reranker")
