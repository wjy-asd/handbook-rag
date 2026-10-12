from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ragas.llms import LangchainRagasLLM
from ragas.embeddings import LangchainRagasEmbeddings

# ---------------------- 配置（直接用你本地已有的模型） ----------------------
# 评估Judge模型：qwen2.5:7b-instruct-q4_K_M
llm = ChatOllama(
    model="qwen2.5:7b-instruct-q4_K_M",
    temperature=0
)
ragas_llm = LangchainRagasLLM(llm=llm)

# RAGAS计算指标需要embedding，直接用bge-m3
emb = OllamaEmbeddings(model="bge-m3")
ragas_emb = LangchainRagasEmbeddings(embedding=emb)

# ---------------------- 你的测试数据集 ----------------------
# 格式：question 用户问题 | contexts RAG召回的chunk列表 | answer RAG输出结果 | ground_truth 标准答案
data_samples = [
    {
        "question": "奖学金申请截止时间是什么时候？",
        "contexts": ["学校每年9月20日前提交奖学金申请材料，逾期不予受理。"],
        "answer": "奖学金申请需要在每年9月20日前提交材料。",
        "ground_truth": "奖学金申请截止时间为每年9月20日。"
    },
    {
        "question": "挂科的学生能不能参评三好学生？",
        "contexts": ["参评三好学生要求本学年所有课程无不及格记录。"],
        "answer": "挂科的学生不能参评三好学生。",
        "ground_truth": "挂科学生不可以参评三好学生。"
    },
    # 在这里批量扩充你的50~100条华商制度测试样例
]

ds = Dataset.from_list(data_samples)

# ---------------------- 开始评估 ----------------------
result = evaluate(
    ds,
    metrics=[
        faithfulness,      # 忠实度（幻觉检测）
        answer_relevancy,  # 答案相关性
        context_precision, # 上下文精确率
        context_recall,    # 上下文召回率
    ],
    llm=ragas_llm,
    embeddings=ragas_emb
)

print("===== RAG评估结果 =====")
print(result)
# 转成df方便保存、看每条样本得分
df = result.to_pandas()
print(df)
# 输出csv留存，后续消融实验对比
df.to_csv("rag_eval_result.csv", index=False, encoding="utf-8-sig")
