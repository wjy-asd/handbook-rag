"""Pluggable reranking interfaces for retrieved candidates."""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Protocol
import json
import math
import time
import os

try:
    import requests
except ImportError:  # Optional for the local Transformers-only environment.
    requests = None



class Reranker(Protocol):
    def score(self, query: str, content: str, metadata: Dict[str, Any]) -> float:
        ...


class IdentityReranker:
    """Deterministic test/default adapter that preserves candidate order."""
    def score(self, query: str, content: str, metadata: Dict[str, Any]) -> float:
        return 0.0


class CallableReranker:
    """Adapter for a local cross-encoder or other bounded scoring function."""
    def __init__(self, scorer: Callable[[str, str], float]):
        self.scorer = scorer

    def score(self, query: str, content: str, metadata: Dict[str, Any]) -> float:
        return _bounded_score(self.scorer(query, content), "Callable reranker")


class RerankerError(RuntimeError):
    """Raised when a local reranker cannot return a validated numeric score."""


def _bounded_score(value: Any, source: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RerankerError(f"{source} did not return a numeric score")
    score = float(value)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise RerankerError(f"{source} score must be finite and within [0, 1]")
    return score


class Qwen3TransformersReranker:
    """Official Qwen3 yes/no-logit scorer using a local Transformers model.

    The model is intentionally loaded lazily and the optional dependencies are
    imported only when this adapter is instantiated.  This keeps the normal
    Ollama/API environment lightweight while providing a real CrossEncoder
    path when a compatible model is available locally.
    """

    DEFAULT_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"

    def __init__(self, model_name: str = "Qwen/Qwen3-Reranker-0.6B",
                 instruction: str = DEFAULT_INSTRUCTION, max_length: int = 2048,
                 device: str = None):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RerankerError(
                "Qwen3 Transformers reranker requires torch and transformers in an isolated environment"
            ) from exc
        self._torch = torch
        self.model_name = model_name
        self.instruction = instruction
        self.max_length = max_length
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
            self.tokenizer.padding_side = "left"
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model = AutoModelForCausalLM.from_pretrained(model_name)
            self.model.to(self.device).eval()
            self.true_token_id = self._single_token_id("yes")
            self.false_token_id = self._single_token_id("no")
        except Exception as exc:
            raise RerankerError(f"无法加载 Qwen3 Transformers reranker: {exc}") from exc

    def _single_token_id(self, value: str) -> int:
        token_ids = self.tokenizer(value, add_special_tokens=False).input_ids
        if len(token_ids) != 1:
            raise RerankerError(f"模型 tokenizer 未将 {value!r} 编码为单一 token")
        return int(token_ids[0])

    def _format_prompt(self, query: str, content: str) -> str:
        return (
            "<|im_start|>system\n"
            "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
            "Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
            "<|im_start|>user\n"
            f"<Instruct>: {self.instruction}\n\n"
            f"<Query>: {query}\n\n"
            f"<Document>: {content}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

    def score(self, query: str, content: str, metadata: Dict[str, Any]) -> float:
        prompt = self._format_prompt(query, content)
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self._torch.no_grad():
            logits = self.model(**inputs).logits[:, -1, :]
        pair_logits = logits[:, [self.false_token_id, self.true_token_id]]
        probability = self._torch.softmax(pair_logits, dim=1)[0, 1].item()
        return _bounded_score(probability, "Qwen3 yes/no logits")


class SentenceTransformersReranker:
    """Lazy local CrossEncoder adapter with strict numeric validation.

    Loading is opt-in because model weights are intentionally not part of the
    normal API/OCR environment.  The adapter never falls back to lexical or
    generation scores.
    """

    def __init__(self, model_name: str, device: str = None, max_length: int = 512,
                 local_files_only: bool = False):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RerankerError(
                "SentenceTransformers CrossEncoder requires the isolated reranker environment"
            ) from exc
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.local_files_only = local_files_only
        try:
            kwargs = {"max_length": max_length}
            if device:
                kwargs["device"] = device
            if local_files_only:
                kwargs["local_files_only"] = True
            self.model = CrossEncoder(model_name, **kwargs)
        except Exception as exc:
            raise RerankerError(f"无法加载 CrossEncoder reranker: {exc}") from exc

    def score(self, query: str, content: str, metadata: Dict[str, Any]) -> float:
        try:
            value = self.model.predict([(query, content)], show_progress_bar=False)
            score = float(value[0])
        except Exception as exc:
            raise RerankerError(f"CrossEncoder 推理失败: {exc}") from exc
        return _bounded_score(score, "CrossEncoder")


class OllamaReranker:
    """Strict JSON-judge adapter for an explicitly configured Ollama model.

    This is not a CrossEncoder. The known Qwen3-Reranker GGUF exposed through
    Ollama's generation endpoint is intentionally not used as a default.
    """

    def __init__(self, model_name: str | None = None, base_url: str | None = None,
                 timeout: float = 60.0, max_attempts: int = 2):
        self.model_name = (
            model_name or os.getenv("RAG_OLLAMA_RERANK_MODEL", "").strip()
        )
        if not self.model_name:
            raise RerankerError(
                "Ollama JSON judge requires explicit RAG_OLLAMA_RERANK_MODEL; "
                "the incompatible Qwen3 reranker GGUF is not a default"
            )
        self.base_url = (
            base_url
            or os.getenv("RAG_OLLAMA_BASE_URL")
            or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        ).rstrip("/")
        self.timeout = timeout
        self.max_attempts = max(1, min(int(max_attempts), 2))
        self.last_latency_seconds = None
        self.last_response_shape = None

    @staticmethod
    def _parse_score(raw: Any) -> float:
        if not isinstance(raw, str):
            raise RerankerError("Ollama JSON judge response must be a JSON string")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RerankerError("Ollama JSON judge returned non-JSON output") from exc
        if not isinstance(parsed, dict) or set(parsed) != {"score"}:
            raise RerankerError(
                "Ollama JSON judge must return exactly one field: score"
            )
        return _bounded_score(parsed["score"], "Ollama JSON judge")

    def score(self, query: str, content: str, metadata: Dict[str, Any]) -> float:
        global requests
        if requests is None:
            import requests as requests_module
            requests = requests_module

        prompt = (
            "You are a relevance judge. Compare the query with the candidate.\n"
            "Return exactly one JSON object with no other text: {\"score\": number}.\n"
            "Use 1.0 for directly answering evidence, 0.5 for partial relevance, "
            "and 0.0 for unrelated text. The score must be between 0 and 1.\n"
            f"<query>{query}</query>\n<candidate>{content}</candidate>"
        )
        last_error: Exception | None = None
        for _attempt in range(self.max_attempts):
            started = time.perf_counter()
            try:
                response = requests.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": self.model_name,
                        "prompt": prompt,
                        "stream": False,
                        "format": "json",
                        "options": {"temperature": 0},
                    },
                    timeout=self.timeout,
                )
                self.last_latency_seconds = time.perf_counter() - started
                response.raise_for_status()
                body = response.json()
                self.last_response_shape = (
                    sorted(body) if isinstance(body, dict) else type(body).__name__
                )
                raw = body.get("response") if isinstance(body, dict) else None
                return self._parse_score(raw)
            except RerankerError as exc:
                last_error = exc
            except Exception as exc:
                last_error = RerankerError(
                    f"Ollama JSON judge request failed: {type(exc).__name__}"
                )
        raise last_error or RerankerError("Ollama JSON judge failed")


def rerank(
        query: str,
        candidates: Iterable[Dict[str, Any]],
        reranker: Reranker,
        top_k: int = 5,
) -> List[Dict[str, Any]]:
    scored = []
    for original_rank, candidate in enumerate(candidates, start=1):
        item = dict(candidate)
        item["originalRank"] = original_rank
        item["rerankScore"] = _bounded_score(
            reranker.score(
                query,
                item.get("content", ""),
                item.get("metadata", {}),
            ),
            "Reranker",
        )
        scored.append(item)
    scored.sort(key=lambda item: (-item["rerankScore"], item["originalRank"], str(item.get("chunkId", item.get("id", "")))))
    return scored[:top_k]
