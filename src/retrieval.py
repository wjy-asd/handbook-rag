"""Lightweight Vector/BM25 retrieval primitives with RRF fusion."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Sequence


def tokenize_chinese(text: str) -> List[str]:
    """Tokenize Chinese as unigrams plus bigrams and preserve ASCII terms."""
    tokens = []
    for part in re.findall(r"[\u4e00-\u9fff]+|[A-Za-z0-9_]+", text):
        if re.fullmatch(r"[\u4e00-\u9fff]+", part):
            tokens.extend(list(part))
            tokens.extend(part[index:index + 2] for index in range(len(part) - 1))
        else:
            tokens.append(part.lower())
    return tokens


@dataclass
class RetrievalResult:
    chunk_id: str
    content: str
    metadata: Dict[str, Any]
    score: float
    source: str

    def as_dict(self) -> Dict[str, Any]:
        return {
            "chunkId": self.chunk_id,
            "content": self.content,
            "metadata": self.metadata,
            "score": self.score,
            "retrievalSource": self.source,
        }


class BM25Retriever:
    def __init__(self, chunks: Iterable[Dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.chunks = list(chunks)
        self.tokens = [tokenize_chinese(chunk.get("content", "")) for chunk in self.chunks]
        self.doc_lengths = [len(tokens) for tokens in self.tokens]
        self.avgdl = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0
        self.document_frequency = Counter()
        for tokens in self.tokens:
            self.document_frequency.update(set(tokens))

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        query_tokens = tokenize_chinese(query)
        n_docs = len(self.chunks)
        scored = []
        for index, tokens in enumerate(self.tokens):
            term_frequency = Counter(tokens)
            score = 0.0
            for token in query_tokens:
                df = self.document_frequency.get(token, 0)
                if not df:
                    continue
                idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                tf = term_frequency.get(token, 0)
                denominator = tf + self.k1 * (1 - self.b + self.b * self.doc_lengths[index] / self.avgdl) if self.avgdl else 1.0
                score += idf * (tf * (self.k1 + 1) / denominator if denominator else 0.0)
            chunk = self.chunks[index]
            chunk_id = str(chunk.get("chunkId") or chunk.get("id"))
            scored.append(RetrievalResult(
                chunk_id=chunk_id,
                content=chunk.get("content", ""),
                metadata=chunk.get("metadata", {}),
                score=score,
                source="bm25",
            ))
        scored.sort(key=lambda item: (-item.score, item.chunk_id))
        return scored[:top_k]


def reciprocal_rank_fusion(
        rankings: Sequence[Sequence[RetrievalResult]],
        rrf_k: int = 60,
        top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Fuse ranked lists while preserving original scores and sources."""
    fused = defaultdict(lambda: {
        "rrfScore": 0.0,
        "retrievalSources": [],
        "sourceScores": {},
        "result": None,
    })
    for ranking in rankings:
        for rank, result in enumerate(ranking, start=1):
            item = fused[result.chunk_id]
            item["rrfScore"] += 1.0 / (rrf_k + rank)
            if result.source not in item["retrievalSources"]:
                item["retrievalSources"].append(result.source)
            item["sourceScores"][result.source] = result.score
            if item["result"] is None:
                item["result"] = result
    ordered = sorted(
        fused.values(),
        key=lambda item: (-item["rrfScore"], item["result"].chunk_id),
    )
    output = []
    for item in ordered[:top_k]:
        result = item["result"]
        output.append({
            "chunkId": result.chunk_id,
            "content": result.content,
            "metadata": result.metadata,
            "rrfScore": item["rrfScore"],
            "retrievalSources": item["retrievalSources"],
            "sourceScores": item["sourceScores"],
        })
    return output


class HybridRetriever:
    def __init__(self, bm25: BM25Retriever, vector_search: Callable[[str, int], Sequence[Dict[str, Any]]]):
        self.bm25 = bm25
        self.vector_search = vector_search

    def retrieve(self, query: str, top_k: int = 5, candidate_k: int = 10) -> List[Dict[str, Any]]:
        bm25_results = self.bm25.retrieve(query, top_k=candidate_k)
        raw_vector = self.vector_search(query, candidate_k)
        vector_results = []
        for item in raw_vector:
            chunk_id = str(item.get("chunkId") or item.get("id"))
            vector_results.append(RetrievalResult(
                chunk_id=chunk_id,
                content=item.get("content", ""),
                metadata=item.get("metadata", {}),
                # Distance is not a probability and must not be treated as a
                # confidence score; negate it only for descending sort order.
                score=float(item["score"]) if item.get("score") is not None
                else -float(item.get("distance", 0.0)),
                source="vector",
            ))
        return reciprocal_rank_fusion([vector_results, bm25_results], top_k=top_k)
