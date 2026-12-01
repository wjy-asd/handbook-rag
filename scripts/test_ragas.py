"""Run a small, explicit Ragas smoke evaluation with local Ollama models."""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--llm-model", default="qwen2.5:7b-instruct-q4_K_M")
    parser.add_argument("--embedding-model", default="bge-m3")
    args = parser.parse_args()

    from datasets import Dataset
    from langchain_ollama import ChatOllama, OllamaEmbeddings
    from ragas import evaluate
    from ragas.embeddings import LangchainRagasEmbeddings
    from ragas.llms import LangchainRagasLLM
    from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

    samples = [
        {"question": "奖学金申请截止时间是什么时候？", "contexts": ["学校每年9月20日前提交奖学金申请材料，逾期不予受理。"], "answer": "奖学金申请需要在每年9月20日前提交材料。", "ground_truth": "奖学金申请截止时间为每年9月20日。"},
        {"question": "挂科的学生能不能参评三好学生？", "contexts": ["参评三好学生要求本学年所有课程无不及格记录。"], "answer": "挂科的学生不能参评三好学生。", "ground_truth": "挂科学生不可以参评三好学生。"},
    ]
    result = evaluate(
        Dataset.from_list(samples),
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=LangchainRagasLLM(llm=ChatOllama(model=args.llm_model, temperature=0)),
        embeddings=LangchainRagasEmbeddings(embedding=OllamaEmbeddings(model=args.embedding_model)),
    )
    print(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_pandas().to_csv(args.output, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
