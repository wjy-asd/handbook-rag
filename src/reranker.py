"""Pluggable reranking interfaces for retrieved candidates."""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Protocol
import json
import re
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
        return float(self.scorer(query, content))


class RerankerError(RuntimeError):
    """Raised when a local reranker cannot return a validated numeric score."""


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
        if not isinstance(probability, (int, float)) or not 0.0 <= float(probability) <= 1.0:
            raise RerankerError("Qwen3 yes/no logits 未产生有效概率")
        return float(probability)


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
        if not (score == score and score not in (float("inf"), float("-inf"))):
            raise RerankerError("CrossEncoder 返回 NaN/Inf")
        return score


class OllamaReranker:
    """Strict Ollama adapter; never converts a generation into a score silently."""
    def __init__(self, model_name: str = "sam860/qwen3-reranker:0.6b-Q8_0",
                 base_url: str = None, timeout: float = 60.0):
        self.model_name = model_name
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout
        self.last_latency_seconds = None

    def score(self, query: str, content: str, metadata: Dict[str, Any]) -> float:
        global requests
        if requests is None:
            import requests as requests_module
            requests = requests_module

        prompt = (
            "Return only JSON: {\"score\": number}. Score relevance from 0 to 1.\n"
            f"Query: {query}\nCandidate: {content}"
        )
        started = time.perf_counter()
        response = requests.post(
            f"{self.base_url}/api/generate",
            json={"model": self.model_name, "prompt": prompt, "stream": False,
                  "format": "json", "options": {"temperature": 0}},
            timeout=self.timeout,
        )
        self.last_latency_seconds = time.perf_counter() - started
        response.raise_for_status()
        body = response.json()
        raw = body.get("response", "")
        try:
            parsed = json.loads(raw)
        except (TypeError, json.JSONDecodeError) as exc:
            match = re.search(r"\{.*\}", str(raw), re.S)
            if not match:
                raise RerankerError("reranker 未返回 JSON score") from exc
            parsed = json.loads(match.group(0))
        score = parsed.get("score") if isinstance(parsed, dict) else None
        if not isinstance(score, (int, float)) or not 0 <= float(score) <= 1:
            raise RerankerError("reranker 返回缺少 0-1 score")
        return float(score)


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
        item["rerankScore"] = reranker.score(
            query,
            item.get("content", ""),
            item.get("metadata", {}),
        )
        scored.append(item)
    scored.sort(key=lambda item: (-item["rerankScore"], item["originalRank"], str(item.get("chunkId", item.get("id", "")))))
    return scored[:top_k]
