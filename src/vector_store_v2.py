"""Isolated, metadata-validating Chroma adapter for the next index version."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings


class V2IndexError(ValueError):
    pass


class ChromaV2Store:
    """Never defaults to or accepts the legacy ``artifacts/vector_db`` path."""

    def __init__(
            self,
            persist_directory: str = "./artifacts/vector_db_v2",
            collection_name: str = "student_handbook_v2",
            client=None,
    ):
        path = Path(persist_directory)
        if path.name == "vector_db" and path.parent.name == "artifacts":
            raise V2IndexError("拒绝使用旧生产 Chroma 路径 artifacts/vector_db")
        if collection_name == "student_handbook":
            raise V2IndexError("拒绝写入旧 student_handbook collection")
        self.persist_directory = str(path)
        self.collection_name = collection_name
        self.client = client or chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(name=collection_name)

    @staticmethod
    def _metadata(chunk: Dict[str, Any]) -> Dict[str, Any]:
        metadata = dict(chunk.get("metadata") or {})
        required = ["documentId", "chunkId", "fileName", "source", "pageStart", "pageEnd"]
        missing = [key for key in required if metadata.get(key) in (None, "")]
        if missing:
            raise V2IndexError(f"chunk {chunk.get('id')}: 缺少 metadata: {missing}")
        # Chroma metadata values must be scalar; preserve the full provenance
        # fields while avoiding None values.
        return {key: ("" if value is None else value) for key, value in metadata.items()}

    def upsert_chunks(self, chunks: List[Dict[str, Any]], embeddings: List[List[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise V2IndexError("chunks 与 embeddings 数量不一致")
        ids, documents, metadatas = [], [], []
        for chunk, embedding in zip(chunks, embeddings):
            chunk_id = chunk.get("chunkId") or chunk.get("id")
            if not chunk_id:
                raise V2IndexError("chunk 缺少稳定 chunkId")
            ids.append(str(chunk_id))
            documents.append(chunk.get("content", ""))
            metadatas.append(self._metadata(chunk))
        if ids:
            self.collection.upsert(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings,
            )

    def delete_document(self, document_id: str) -> None:
        self.collection.delete(where={"documentId": document_id})

    def query(self, query_embedding: List[float], top_k: int = 5, where: Optional[Dict] = None):
        return self.collection.query(query_embeddings=[query_embedding], n_results=top_k, where=where)

    def count(self) -> int:
        return self.collection.count()
