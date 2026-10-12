#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Embedding 模型封装
支持 Ollama 的 embedding 模型（如 bge-m3:latest）
"""
import time
import requests
from typing import List


class OllamaEmbedding:
    """Ollama embedding 客户端"""

    def __init__(self, model_name: str = "bge-m3:latest", base_url: str = "http://localhost:11434",
                 max_retries: int = 2, sleep_sec: float = 0.3, max_text_len: int = 1800):
        self.model_name = model_name
        self.base_url = base_url.rstrip('/')
        self.max_retries = max_retries
        self.sleep_sec = sleep_sec
        self.max_text_len = max_text_len
        self._check_model_available()

    def _check_model_available(self):
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            resp.raise_for_status()
            models = resp.json().get("models", [])
            available = any(
                m.get("name") == self.model_name or m.get("name").startswith(self.model_name.split(':')[0])
                for m in models
            )
            if not available:
                print(f"模型 {self.model_name} 未在 Ollama 中找到，请先 pull: ollama pull {self.model_name}")
            else:
                print(f"找到模型: {self.model_name}")
        except Exception as e:
            print(f"无法连接 Ollama: {e}")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        embeddings = []
        total = len(texts)
        for idx, text in enumerate(texts):
            print(f"{idx + 1}/{total}")
            if len(text) > self.max_text_len:
                text = text[:self.max_text_len]
            emb = self.embed_query(text)
            embeddings.append(emb)
            if self.sleep_sec > 0:
                time.sleep(self.sleep_sec)
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        zero_vec = [0.0] * 1024
        for attempt in range(self.max_retries + 1):
            try:
                resp = requests.post(
                    f"{self.base_url}/api/embeddings",
                    json={"model": self.model_name, "prompt": text},
                    timeout=60
                )
                resp.raise_for_status()
                data = resp.json()
                embedding = data.get("embedding")
                if embedding is None:
                    raise ValueError("embedding 返回为空")
                return embedding
            except requests.exceptions.RequestException as e:
                if attempt < self.max_retries:
                    wait_time = 1.0 * (attempt + 1)
                    print(f"请求失败，重试 {attempt + 1}/{self.max_retries} 等待 {wait_time}s")
                    time.sleep(wait_time)
                else:
                    print(f"多次重试失败 {e}")
                    if hasattr(e, 'response') and e.response:
                        print(f"响应内容 {e.response.text[:300]}")
            except Exception as e:
                print(f"获取向量失败 {e}")
                break
        return zero_vec
