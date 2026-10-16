import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.llm_provider import DeepSeekChatModel, ProviderError, provider_for_role


class DeepSeekProviderTests(unittest.TestCase):
    def test_missing_key_fails_closed_without_network_call(self):
        old = os.environ.pop("DEEPSEEK_API_KEY", None)
        try:
            model = DeepSeekChatModel()
            with patch("src.llm_provider.requests.post") as post:
                with self.assertRaises(ProviderError):
                    model.invoke("return JSON")
                post.assert_not_called()
        finally:
            if old is not None:
                os.environ["DEEPSEEK_API_KEY"] = old

    def test_chat_completions_uses_json_object_not_ollama_schema(self):
        response = SimpleNamespace(
            status_code=200,
            raise_for_status=lambda: None,
            json=lambda: {
                "choices": [{"message": {"content": '{"answer":"ok"}'}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            },
        )
        with patch("src.llm_provider.requests.post", return_value=response) as post:
            model = DeepSeekChatModel(api_key="test", json_output=True)
            result = model.invoke("return JSON")
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "deepseek-flash")
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertNotIn("format", payload)
        self.assertEqual(result.usage["total_tokens"], 5)

    def test_role_defaults_keep_local_mode(self):
        old = os.environ.pop("RAG_LLM_MODE", None)
        try:
            self.assertEqual(provider_for_role("judge"), "local")
            self.assertEqual(provider_for_role("generation"), "local")
        finally:
            if old is not None:
                os.environ["RAG_LLM_MODE"] = old

    def test_http_errors_are_classified_without_logging_response_body(self):
        for status, marker in ((401, "authentication_error"), (402, "billing_or_balance_error"),
                               (429, "rate_limit"), (503, "provider_server_error")):
            response = SimpleNamespace(status_code=status, raise_for_status=lambda: None)
            with self.subTest(status=status), patch("src.llm_provider.requests.post", return_value=response):
                with self.assertRaisesRegex(ProviderError, marker):
                    DeepSeekChatModel(api_key="test").invoke("return JSON")


if __name__ == "__main__":
    unittest.main()
