"""Embed an already-produced isolated chunks.json into a new V2 Chroma index."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.embedding import OllamaEmbedding
from src.vector_store_v2 import ChromaV2Store


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--summary", required=True)
    args = parser.parse_args()
    chunks_path = Path(args.chunks)
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    if not chunks:
        raise RuntimeError("chunks.json 为空")
    embedder = OllamaEmbedding()
    embeddings = embedder.embed_documents(
        [chunk["content"] for chunk in chunks],
        [chunk["chunkId"] for chunk in chunks],
    )
    store = ChromaV2Store(args.index, args.collection)
    store.upsert_chunks(chunks, embeddings)
    summary_path = Path(args.summary)
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary.update({"chunks": len(chunks), "indexCount": store.count(), "embeddingBaseUrl": embedder.base_url})
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"INDEX_COUNT={store.count()}")


if __name__ == "__main__":
    main()
