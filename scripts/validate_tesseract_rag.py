"""Validate retrieval and grounded generation against the isolated Tesseract index."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import requests

from src.embedding import OllamaEmbedding
from src.vector_store_v2 import ChromaV2Store


def ask(model: str, prompt: str, base: str) -> str:
    response = requests.post(
        f"{base}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False},
        timeout=180,
    )
    response.raise_for_status()
    return response.json().get("response", "").strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    base = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    embedder = OllamaEmbedding(base_url=base)
    store = ChromaV2Store(args.index, args.collection)
    queries = [
        "学生手册中关于奖学金或奖励的规定是什么？",
        "学校的校历、注册或学籍管理有什么要求？",
    ]
    retrieval = []
    for query in queries:
        hits = store.query_results(embedder.embed_query(query), top_k=5)
        retrieval.append({
            "query": query,
            "hitCount": len(hits),
            "pages": [h["metadata"].get("pageStart") for h in hits],
            "chunkIds": [h["id"] for h in hits],
            "nonEmpty": all(bool((h.get("content") or "").strip()) for h in hits),
        })
    grounded = retrieval[0]
    hits = store.query_results(embedder.embed_query(grounded["query"]), top_k=4)
    context = "\n\n".join(
        f"[页码 {h['metadata'].get('pageStart')}-{h['metadata'].get('pageEnd')}] {h['content']}"
        for h in hits
    )
    answer = ask(
        "qwen2.5:7b-instruct-q4_K_M",
        "你是学生手册问答助手。只能依据给定资料回答；回答末尾列出引用页码。\n"
        f"问题：{grounded['query']}\n资料：\n{context}",
        base,
    )
    refusal_query = "请告诉我今天比特币的实时价格和天气。"
    refusal = ask(
        "qwen2.5:7b-instruct-q4_K_M",
        "你只能回答学生手册中的内容。对资料外问题必须明确拒答，不能编造。\n"
        f"问题：{refusal_query}",
        base,
    )
    report = {
        "indexCount": store.count(),
        "embeddingModel": embedder.model_name,
        "ollamaBaseUrl": base,
        "retrieval": retrieval,
        "groundedAnswer": answer,
        "groundedAnswerHasPageReference": any(token in answer for token in ["页", "第"]),
        "refusalQuery": refusal_query,
        "refusalAnswer": refusal,
        "refusalNonEmpty": bool(refusal),
    }
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "indexCount": report["indexCount"],
        "retrievalHitCounts": [item["hitCount"] for item in retrieval],
        "retrievalPages": [item["pages"] for item in retrieval],
        "groundedAnswerHasPageReference": report["groundedAnswerHasPageReference"],
        "refusalNonEmpty": report["refusalNonEmpty"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
