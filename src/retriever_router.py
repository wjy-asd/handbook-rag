"""Small mode router for vector, hybrid and reranked retrieval backends."""
from __future__ import annotations

from typing import Any, Callable, Dict, List

from src.citation import classify_evidence_role
from src.reranker import IdentityReranker, rerank


class RetrieverModeError(ValueError):
    pass


class V2VectorRetriever:
    """Adapter connecting an embedding client and the isolated V2 store."""
    def __init__(self, store, embedder):
        self.store = store
        self.embedder = embedder

    def retrieve(self, query: str, top_k: int = 5, document_ids=None):
        vector = self.embedder.embed_query(query)
        where = None
        if document_ids:
            ids = list(dict.fromkeys(document_ids))
            where = {"documentId": ids[0]} if len(ids) == 1 else {"documentId": {"$in": ids}}
        if where is None:
            results = self.store.query_results(vector, top_k=top_k)
        else:
            results = self.store.query_results(vector, top_k=top_k, where=where)
        # Chroma distance is a ranking signal, not a probability.  Preserve
        # the raw distance and expose its negation only as a sortable score.
        for item in results:
            if item.get("distance") is not None:
                item["score"] = -float(item["distance"])
        return results


class RetrieverRouter:
    def __init__(self, vector_retrieve: Callable, hybrid_retrieve: Callable = None,
                 reranker=None, mode: str = "vector", candidate_k: int = 12):
        self.vector_retrieve = vector_retrieve
        self.hybrid_retrieve = hybrid_retrieve
        self.reranker = reranker
        self.candidate_k = max(1, int(candidate_k))
        self.set_mode(mode)

    def set_mode(self, mode: str) -> None:
        aliases = {"vector_only": "vector", "hybrid_rerank": "hybrid_reranker"}
        mode = aliases.get(mode, mode)
        if mode not in {"vector", "hybrid", "hybrid_reranker"}:
            raise RetrieverModeError(f"不支持的检索模式: {mode}")
        if mode != "vector" and self.hybrid_retrieve is None:
            raise RetrieverModeError(f"模式 {mode} 缺少 hybrid backend")
        if mode == "hybrid_reranker" and self.reranker is None:
            raise RetrieverModeError("hybrid_reranker 缺少 reranker")
        self.mode = mode

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if self.mode == "vector":
            return list(self.vector_retrieve(query, top_k))
        candidate_k = self.candidate_k if self.mode == "hybrid_reranker" else top_k
        candidates = list(self.hybrid_retrieve(query, candidate_k))
        if self.mode == "hybrid_reranker":
            factual_candidates = [
                item for item in candidates
                if classify_evidence_role(item) == "content"
            ]
            return rerank(
                query, factual_candidates,
                self.reranker or IdentityReranker(), top_k=top_k,
            )
        return candidates[:top_k]
