"""Safe, isolated document registry and V2 index manager.

The manager deliberately owns only a new V2 directory.  It never reads from
or writes to the legacy production collection.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.document_ingestion import document_id_for, sha256_file
from src.embedding import OllamaEmbedding
from src.pipeline import ingest_pdf_v2
from src.multiformat_ingestion import ingest_text_format
from src.retriever_router import V2VectorRetriever
from src.retriever_router import RetrieverRouter
from src.retrieval import BM25Retriever, HybridRetriever
from src.vector_store_v2 import ChromaV2Store


class DocumentManager:
    def __init__(self, root: str = "artifacts/service_v2", store=None, embedder=None, max_pages: int = 3):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.registry_path = self.root / "documents.json"
        self.store = store or ChromaV2Store(str(self.root / "vector_db"), "student_handbook_service_v2")
        self.embedder = embedder or OllamaEmbedding()
        self.max_pages = max(1, int(max_pages))
        self.registry = self._load_registry()

    def _load_registry(self) -> Dict[str, Dict[str, Any]]:
        if not self.registry_path.exists():
            return {}
        return json.loads(self.registry_path.read_text(encoding="utf-8"))

    def _save_registry(self) -> None:
        temporary = self.registry_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.registry, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.registry_path)

    def list_documents(self) -> List[Dict[str, Any]]:
        return list(self.registry.values())

    def index_pdf(self, pdf_path: str | Path, file_name: Optional[str] = None,
                  page_numbers: Optional[List[int]] = None) -> Dict[str, Any]:
        path = Path(pdf_path).resolve()
        if path.suffix.lower() != ".pdf":
            raise ValueError("仅支持 PDF 文件")
        if not path.is_file():
            raise FileNotFoundError(str(path))
        pages = sorted(set(page_numbers or []))
        if not pages or len(pages) > self.max_pages:
            raise ValueError(f"必须显式指定 1-{self.max_pages} 个物理页码")
        name = Path(file_name or path.name).name
        digest = sha256_file(path)
        for record in self.registry.values():
            if record["documentHash"] == digest:
                return {**record, "duplicate": True}
        document_id = document_id_for(name, digest)
        chunks = ingest_pdf_v2(path, file_name=name, page_numbers=pages,
                               source=name, document_id=document_id,
                               document_hash=digest)
        embeddings = self.embedder.embed_documents(
            [chunk["content"] for chunk in chunks],
            [chunk["metadata"]["chunkId"] for chunk in chunks],
        )
        self.store.upsert_chunks(chunks, embeddings)
        record = {
            "documentId": document_id,
            "fileName": name,
            "documentHash": digest,
            "pages": pages,
            "chunkCount": len(chunks),
            "status": "ready",
        }
        self.registry[document_id] = record
        self._save_registry()
        (self.root / f"{document_id}.chunks.json").write_text(
            json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return {**record, "duplicate": False}

    def index_document(self, path: str | Path, file_name: Optional[str] = None,
                       page_numbers: Optional[List[int]] = None) -> Dict[str, Any]:
        """Index PDF or structure-aware DOCX/TXT/Markdown in the same V2 store."""
        path = Path(path).resolve()
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return self.index_pdf(path, file_name, page_numbers)
        if suffix not in {".docx", ".txt", ".md", ".markdown"}:
            raise ValueError("仅支持 PDF、DOCX、TXT 和 Markdown")
        if not path.is_file():
            raise FileNotFoundError(str(path))
        name = Path(file_name or path.name).name
        digest = sha256_file(path)
        for record in self.registry.values():
            if record["documentHash"] == digest:
                return {**record, "duplicate": True}
        document_id = document_id_for(name, digest)
        chunks = ingest_text_format(path, name, name, document_id, digest)
        if not chunks:
            raise ValueError("文档没有可索引内容")
        embeddings = self.embedder.embed_documents(
            [chunk["content"] for chunk in chunks],
            [chunk["metadata"]["chunkId"] for chunk in chunks],
        )
        self.store.upsert_chunks(chunks, embeddings)
        record = {"documentId": document_id, "fileName": name, "documentHash": digest,
                  "fileType": suffix.lstrip("."), "chunkCount": len(chunks), "status": "ready"}
        self.registry[document_id] = record
        self._save_registry()
        (self.root / f"{document_id}.chunks.json").write_text(
            json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
        return {**record, "duplicate": False}

    def delete_document(self, document_id: str) -> bool:
        record = self.registry.pop(document_id, None)
        if record is None:
            return False
        self.store.delete_document(document_id)
        chunk_file = self.root / f"{document_id}.chunks.json"
        if chunk_file.exists():
            chunk_file.unlink()
        self._save_registry()
        return True

    def vector_retriever(self):
        return V2VectorRetriever(self.store, self.embedder)

    def retriever(self, mode: str = "vector_only"):
        vector = self.vector_retriever()
        chunks = []
        for record in self.registry.values():
            chunk_file = self.root / f"{record['documentId']}.chunks.json"
            if chunk_file.exists():
                chunks.extend(json.loads(chunk_file.read_text(encoding="utf-8")))
        bm25 = BM25Retriever(chunks)
        hybrid = HybridRetriever(bm25, lambda query, top_k: vector.retrieve(query, top_k))
        return RetrieverRouter(vector.retrieve, hybrid.retrieve, mode=mode)
