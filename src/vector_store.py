#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chroma 向量数据库封装，不传入自定义embedding_function，外部自行计算向量
"""
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any, Optional
import uuid
from pathlib import Path
class ChromaStore:
    def __init__(self,
                 collection_name: str = "student_handbook",
                 persist_directory: str = "./artifacts/vector_db"):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        Path(persist_directory).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(name=self.collection_name)
    def add_documents(self, chunks: List[Dict[str, Any]], embeddings: List[List[float]]):
        if not chunks:
            return
        ids = [str(chunk.get("id", uuid.uuid4().hex)) for chunk in chunks]
        documents = [chunk.get("content", "") for chunk in chunks]
        metadatas = [
            {
                "title": chunk.get("title", ""),
                "level": chunk.get("level", 0),
                "type": chunk.get("type", "parent"),
                "chapter": chunk.get("metadata", {}).get("chapter", ""),
                "article": chunk.get("metadata", {}).get("article", ""),
                "section": chunk.get("metadata", {}).get("section", ""),
                "parent_id": str(chunk.get("parent_id")) if chunk.get("parent_id") is not None else ""
            }
            for chunk in chunks
        ]
        self.collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings
        )
        print(f"成功添加 {len(chunks)} 个文档到集合 '{self.collection_name}'")
    def query(self, query_embedding: List[float], top_k: int = 5, filter_metadata: Optional[Dict] = None) -> List[Dict]:
        res = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filter_metadata
        )
        results = []
        if res and res.get("ids") and len(res["ids"][0]) > 0:
            for idx in range(len(res["ids"][0])):
                item = {
                    "id": res["ids"][0][idx],
                    "content": res["documents"][0][idx],
                    "metadata": res["metadatas"][0][idx],
                    "distance": res["distances"][0][idx]
                }
                results.append(item)
        return results
    def clear(self):
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(name=self.collection_name)
        print(f"已清空集合 '{self.collection_name}'")
    def count(self) -> int:
        return self.collection.count()
