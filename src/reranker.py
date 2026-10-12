"""Pluggable reranking interfaces for retrieved candidates."""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Protocol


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
