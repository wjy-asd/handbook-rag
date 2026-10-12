"""Pluggable reranking interfaces for retrieved candidates."""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Protocol
import json
import re
import time
import os

import requests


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


class OllamaReranker:
    """Strict Ollama adapter; never converts a generation into a score silently."""
    def __init__(self, model_name: str = "sam860/qwen3-reranker:0.6b-Q8_0",
                 base_url: str = None, timeout: float = 60.0):
        self.model_name = model_name
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout
        self.last_latency_seconds = None

    def score(self, query: str, content: str, metadata: Dict[str, Any]) -> float:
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
