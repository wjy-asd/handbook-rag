#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import nest_asyncio
nest_asyncio.apply()
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall, answer_correctness
from langchain_ollama import ChatOllama, OllamaEmbeddings
# 复用你自己的RAG链路，src代码完全不用改动
from src.rag_chain import RAGChain

# ========== 配置 ==========
TEST_CSV = "../data/processed/rag_eval_ready.csv"
RESULT_CSV = "../data/processed/rag_eval_result.csv"
BADCASE_CSV = "../data/processed/rag_badcase.csv"

# 初始化你的RAG
rag = RAGChain()

# ragas裁判模型
judge_llm = ChatOllama(model="qwen2.5:7b-instruct-q4_K_M", temperature=0)
emb = OllamaEmbeddings(model="bge-m3")

# 读取测试集，批量调用RAG
df_test = pd.read_csv(TEST_CSV, encoding="utf-8-sig")
samples = []
for _, row in df_test.iterrows():
    q = row["question"]
    gt = row["ground_truth"]
    res = rag.query(q, top_k=5)
    real_contexts = [s["content"] for s in res["sources"]]
    samples.append({
        "question": q,
        "contexts": real_contexts,
        "answer": res["answer"],
        "ground_truth": gt
    })

ds = Dataset.from_list(samples)

# ragas评估
result = evaluate(
    ds,
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall, answer_correctness],
    llm=judge_llm,
    embeddings=emb
)
print("===== 评估汇总指标 =====")
print(result)
df_res = result.to_pandas()
df_res.to_csv(RESULT_CSV, index=False, encoding="utf-8-sig")

# 提取badcase
threshold = {
    "faithfulness": 0.6,
    "answer_relevancy": 0.6,
    "context_precision": 0.6,
    "context_recall": 0.6,
    "answer_correctness": 0.6
}
bad_df = df_res[
    (df_res["faithfulness"] < threshold["faithfulness"]) |
    (df_res["answer_relevancy"] < threshold["answer_relevancy"]) |
    (df_res["context_precision"] < threshold["context_precision"]) |
    (df_res["context_recall"] < threshold["context_recall"]) |
    (df_res["answer_correctness"] < threshold["answer_correctness"])
]
bad_df.to_csv(BADCASE_CSV, index=False, encoding="utf-8-sig")
print(f"\n✅ 评估结果：{RESULT_CSV}")
print(f"✅ Badcase数量：{len(bad_df)}，保存至 {BADCASE_CSV}")
