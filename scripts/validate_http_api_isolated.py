"""Exercise the FastAPI adapter against the independently built Tesseract index."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--chunks", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.environ["OLLAMA_BASE_URL"] = "http://127.0.0.1:11434"
    from fastapi.testclient import TestClient
    from src.api import create_app
    from src.document_manager import DocumentManager
    from src.embedding import OllamaEmbedding
    from src.vector_store_v2 import ChromaV2Store

    chunks = json.loads(Path(args.chunks).read_text(encoding="utf-8"))
    document_id = chunks[0]["metadata"]["documentId"]
    document_hash = chunks[0]["metadata"].get("documentHash", "")
    root = Path(args.out).with_suffix("")
    root.mkdir(parents=True, exist_ok=True)
    chunks_file = root / f"{document_id}.chunks.json"
    chunks_file.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    manager = DocumentManager(
        root=str(root),
        store=ChromaV2Store(args.index, args.collection),
        embedder=OllamaEmbedding(base_url="http://127.0.0.1:11434"),
        max_pages=339,
        resume_jobs=False,
    )
    manager.registry[document_id] = {
        "documentId": document_id,
        "fileName": chunks[0]["metadata"].get("fileName", "学生手册.pdf"),
        "documentHash": document_hash,
        "fileType": "pdf",
        "pages": list(range(1, 340)),
        "totalPages": 339,
        "chunkCount": len(chunks),
        "status": "ready",
    }
    manager._save_registry()
    app = create_app(manager)
    client = TestClient(app)
    health = client.get("/health")
    ready = client.get("/ready")
    docs = client.get("/api/documents")
    retrieve = client.post("/api/retrieve", json={
        "query": "学生手册中关于奖学金或奖励的规定是什么？",
        "top_k": 5,
        "strategy": "vector_only",
        "document_ids": [document_id],
    })
    chat = client.post("/api/chat", json={
        "query": "学生手册中关于奖学金或奖励的规定是什么？",
        "strategy": "vector_only",
        "document_ids": [document_id],
    })
    refusal = client.post("/api/chat", json={
        "query": "请告诉我今天比特币的实时价格和天气。",
        "strategy": "vector_only",
        "document_ids": [document_id],
    })
    result = {
        "health": {"status": health.status_code, "body": health.json()},
        "ready": {"status": ready.status_code, "body": ready.json()},
        "documents": {"status": docs.status_code, "count": len(docs.json().get("documents", []))},
        "retrieve": {"status": retrieve.status_code, "count": len(retrieve.json().get("results", [])) if retrieve.status_code == 200 else 0},
        "chat": {"status": chat.status_code, "answer": chat.json().get("answer", "") if chat.status_code == 200 else chat.text,
                 "citationStatus": chat.json().get("answerCitationStatus") if chat.status_code == 200 else None},
        "refusal": {"status": refusal.status_code, "answer": refusal.json().get("answer", "") if refusal.status_code == 200 else refusal.text},
    }
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "health": health.status_code,
        "ready": ready.status_code,
        "documents": docs.status_code,
        "retrieve": [retrieve.status_code, len(retrieve.json().get("results", [])) if retrieve.status_code == 200 else 0],
        "chat": chat.status_code,
        "refusal": refusal.status_code,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
