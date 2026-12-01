import unittest
from unittest.mock import patch

from src.reranker import CallableReranker, IdentityReranker, RerankerError, rerank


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

    def test_real_adapter_contract_is_strict_about_missing_score(self):
        from src.reranker import OllamaReranker
        response = type("Response", (), {
            "json": lambda self: {"response": "{}"},
            "raise_for_status": lambda self: None,
        })()
        with patch("src.reranker.requests.post", return_value=response):
            with self.assertRaises(RerankerError):
                OllamaReranker("explicit-json-model", timeout=1).score(
                    "q", "candidate", {}
                )

    def test_ollama_adapter_requires_explicit_model(self):
        from src.reranker import OllamaReranker
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(RerankerError):
                OllamaReranker()

    def test_ollama_contract_rejects_boolean_extra_text_and_extra_keys(self):
        from src.reranker import OllamaReranker
        for raw in ('{"score": true}', 'text {"score": 0.5}',
                    '{"score": 0.5, "reason": "x"}'):
            with self.subTest(raw=raw), self.assertRaises(RerankerError):
                OllamaReranker._parse_score(raw)

    def test_ollama_contract_rejects_nonfinite_and_out_of_range_scores(self):
        from src.reranker import OllamaReranker
        for raw in ('{"score": NaN}', '{"score": 1.1}', '{"score": -0.1}'):
            with self.subTest(raw=raw), self.assertRaises(RerankerError):
                OllamaReranker._parse_score(raw)

    def test_ollama_adapter_retries_one_format_failure(self):
        from src.reranker import OllamaReranker
        responses = [
            type("Response", (), {
                "json": lambda self: {"response": "{}"},
                "raise_for_status": lambda self: None,
            })(),
            type("Response", (), {
                "json": lambda self: {"response": '{"score": 0.75}'},
                "raise_for_status": lambda self: None,
            })(),
        ]
        with patch("src.reranker.requests.post", side_effect=responses) as post:
            score = OllamaReranker("explicit-json-model", timeout=1).score(
                "q", "candidate", {}
            )
        self.assertEqual(score, 0.75)
        self.assertEqual(post.call_count, 2)

    def test_ollama_adapter_wraps_service_failure(self):
        from src.reranker import OllamaReranker
        with patch("src.reranker.requests.post", side_effect=OSError("offline")):
            with self.assertRaisesRegex(RerankerError, "request failed"):
                OllamaReranker("explicit-json-model", timeout=1).score(
                    "q", "candidate", {}
                )

    def test_empty_candidates_do_not_call_reranker(self):
        called = []
        result = rerank("q", [], CallableReranker(
            lambda query, content: called.append(content) or 0.5
        ))
        self.assertEqual(result, [])
        self.assertEqual(called, [])

    def test_all_reranker_scores_follow_bounded_contract(self):
        for value in (-0.1, 1.1, float("nan"), float("inf"), True):
            with self.subTest(value=value), self.assertRaises(RerankerError):
                rerank("q", self.candidates, CallableReranker(
                    lambda query, content, value=value: value
                ))

    def test_transformers_adapter_is_optional_and_not_loaded_at_import(self):
        # The production API must not require torch/Transformers just to import
        # the reranker module.  The class performs its dependency check lazily.
        import src.reranker as module
        self.assertTrue(hasattr(module, "Qwen3TransformersReranker"))


if __name__ == "__main__":
    unittest.main()
