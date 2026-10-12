#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分批向量化入库，外部计算向量传入chroma
"""
import sys
import json
from pathlib import Path

# 将项目根目录添加到 sys.path
PROJECT_ROOT = Path(__file__).parent.parent   # 因为脚本在 scripts/ 下，上一级是项目根
sys.path.insert(0, str(PROJECT_ROOT))

# ✅ 修正导入：从 src 导入
from src.embedding import OllamaEmbedding
from src.vector_store import ChromaStore


def main():
    print("开始分批向量化存储 每批 50 条")
    BATCH_SIZE = 50
    chunks_path = PROJECT_ROOT / "data" / "processed" / "chunks.json"
    if not chunks_path.exists():
        print(f"找不到 chunks.json {chunks_path}")
        print("请先运行切块脚本生成chunks")
        return

    with open(chunks_path, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    total = len(chunks)
    print(f"读取到 {total} 个块")

    print("初始化 Ollama embedding 模型 bge-m3:latest")
    embed_model = OllamaEmbedding(model_name="bge-m3:latest", sleep_sec=0.3)
    store = ChromaStore(collection_name="student_handbook")
    # store.clear()

    for start_idx in range(0, total, BATCH_SIZE):
        end_idx = start_idx + BATCH_SIZE
        batch_chunks = chunks[start_idx:end_idx]
        print(f"批次 {start_idx+1} {end_idx}")
        texts = [chunk["content"] for chunk in batch_chunks]
        print("开始生成向量")
        embeddings = embed_model.embed_documents(texts)
        print("写入 Chroma")
        store.add_documents(batch_chunks, embeddings)

    count = store.count()
    print(f"全部完成 数据库总文档数 {count}")


if __name__ == "__main__":
    main()