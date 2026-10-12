import unittest

from src.retrieval import BM25Retriever, HybridRetriever, reciprocal_rank_fusion, tokenize_chinese


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {"id": "c1", "content": "学生转专业申请条件和流程", "metadata": {"pageStart": 1}},
            {"id": "c2", "content": "奖学金申请条件和评定办法", "metadata": {"pageStart": 2}},
            {"id": "c3", "content": "学生考勤和请假规定", "metadata": {"pageStart": 3}},
        ]

    def test_chinese_tokenizer_does_not_treat_sentence_as_one_token(self):
        tokens = tokenize_chinese("转专业")
        self.assertIn("转", tokens)
        self.assertIn("专业", tokens)

    def test_bm25_returns_keyword_relevant_chunk(self):
        results = BM25Retriever(self.chunks).retrieve("转专业申请", top_k=1)
        self.assertEqual(results[0].chunk_id, "c1")
        self.assertEqual(results[0].source, "bm25")

    def test_rrf_handles_duplicate_candidates_and_single_retriever(self):
        bm25 = BM25Retriever(self.chunks).retrieve("转专业", top_k=2)
        fused = reciprocal_rank_fusion([bm25, bm25], top_k=2)
        self.assertEqual(fused[0]["chunkId"], "c1")
        self.assertEqual(fused[0]["retrievalSources"], ["bm25"])
        self.assertGreater(fused[0]["rrfScore"], 0)

    def test_hybrid_preserves_source_scores_and_fuses_results(self):
        def vector_search(query, top_k):
            return [
                {"id": "c2", "content": "奖学金申请条件和评定办法", "metadata": {}, "score": 0.9},
                {"id": "c1", "content": "学生转专业申请条件和流程", "metadata": {}, "score": 0.8},
            ]

        result = HybridRetriever(BM25Retriever(self.chunks), vector_search).retrieve("转专业", top_k=2)
        self.assertEqual(result[0]["chunkId"], "c1")
        self.assertIn("vector", result[0]["retrievalSources"])
        self.assertIn("bm25", result[0]["retrievalSources"])
        self.assertIn("vector", result[0]["sourceScores"])


if __name__ == "__main__":
    unittest.main()
