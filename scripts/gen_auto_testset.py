#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import nest_asyncio
nest_asyncio.apply()
import json
import pandas as pd
from pathlib import Path
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ragas.testset import TestsetGenerator
from ragas.testset.synthesizers import default_query_distribution
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

# ========== 配置 ==========
BASE_DIR = Path(__file__).parent.parent
BLOCKS_PATH = BASE_DIR / "data" / "processed" / "student_handbook_blocks.json"
OUTPUT_CSV = BASE_DIR / "data" / "processed" / "auto_testset.csv"
EVAL_READY_CSV = BASE_DIR / "data" / "processed" / "rag_eval_ready.csv"

# 校验文件是否存在
if not BLOCKS_PATH.exists():
    raise FileNotFoundError(f"blocks文件不存在：{BLOCKS_PATH.resolve()}")

# 加载带层级的blocks
with open(BLOCKS_PATH, "r", encoding="utf-8") as f:
    raw_blocks = json.load(f)

docs = []
for block in raw_blocks:
    content = block.get("content", "").strip()
    if not content:
        continue
    meta = block.get("metadata", {})
    docs.append(Document(page_content=content, metadata=meta))
print(f"✅ 加载文档块数量：{len(docs)}")

# 初始化ollama模型，开启json格式约束，降低温度提升格式稳定性
llm_raw = ChatOllama(
    model="qwen2.5:7b-instruct-q4_K_M",
    temperature=0.1,
    format="json",
    num_ctx=4096
)
emb_raw = OllamaEmbeddings(model="bge-m3")

generator_llm = LangchainLLMWrapper(llm_raw)
generator_emb = LangchainEmbeddingsWrapper(emb_raw)

generator = TestsetGenerator(
    llm=generator_llm,
    embedding_model=generator_emb
)

# 获取默认问题分布
query_dist = default_query_distribution(generator_llm)

# 先生成少量测试，降低压力
testset = generator.generate_with_langchain_docs(
    docs,
    testset_size=3,
    query_distribution=query_dist
)

df = testset.to_pandas()
df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

eval_df = df[["question", "ground_truth"]].copy()
eval_df.to_csv(EVAL_READY_CSV, index=False, encoding="utf-8-sig")
print(f"\n✅ 完整测试集保存：{OUTPUT_CSV.resolve()}")
print(f"✅ 评估输入文件：{EVAL_READY_CSV.resolve()}")
