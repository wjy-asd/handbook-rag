#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG主问答链路，检索上下文+调用LLM生成回答
统一简洁高效提示词，无特殊符号
"""
from typing import Dict, List
import os
import requests
from src.vector_store import ChromaStore
from src.embedding import OllamaEmbedding


class RAGChain:
    def __init__(self,
                 collection_name: str = "student_handbook",
                 persist_directory: str = "./artifacts/vector_db",
                 llm_model: str = "qwen2.5:7b-instruct-q4_K_M",
                 ollama_url: str = None):
        self.ollama_url = (ollama_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        self.embed_model = OllamaEmbedding(model_name="bge-m3:latest", base_url=self.ollama_url)
        self.store = ChromaStore(
            collection_name=collection_name,
            persist_directory=persist_directory
        )
        self.llm_model = llm_model

    def query(self, question: str, top_k: int = 5) -> Dict:
        # 手动生成问题向量
        q_embedding = self.embed_model.embed_query(question)
        results = self.store.query(query_embedding=q_embedding, top_k=top_k)
        contexts = [r["content"] for r in results]

        context_text = "\n\n".join(contexts)
        # ✅ 优化后简洁提示词：无特殊符号，高效平实
        prompt = f"""你是广州华商学院学生手册助手，请根据提供的手册内容回答用户问题。

参考手册内容：
{context_text}

用户问题：{question}

回答要求：基于参考内容给出准确简洁答案。参考内容没有相关信息，请直接说明无相关资料。"""

        response = requests.post(
            f"{self.ollama_url}/api/generate",
            json={
                "model": self.llm_model,
                "prompt": prompt,
                "stream": False,
                "temperature": 0.3
            },
            timeout=60
        )
        response.raise_for_status()
        answer = response.json().get("response", "生成回答失败")

        return {
            "question": question,
            "answer": answer,
            "sources": [
                {
                    "content": r["content"][:300] + "...",
                    "metadata": r["metadata"],
                    "distance": r["distance"]
                }
                for r in results
            ]
        }
