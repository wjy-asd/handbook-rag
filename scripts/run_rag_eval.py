"""Evaluate the project RAG chain with Ragas and export bad cases."""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--badcases", type=Path, required=True)
    parser.add_argument("--llm-model", default="qwen2.5:7b-instruct-q4_K_M")
    parser.add_argument("--embedding-model", default="bge-m3")
    args = parser.parse_args()

    import nest_asyncio
    import pandas as pd
    from datasets import Dataset
    from langchain_ollama import ChatOllama, OllamaEmbeddings
    from ragas import evaluate
    from ragas.metrics import answer_correctness, answer_relevancy, context_precision, context_recall, faithfulness
    from src.rag_chain import RAGChain

    nest_asyncio.apply()
    rag = RAGChain()
    frame = pd.read_csv(args.input, encoding="utf-8-sig")
    samples = []
    for _, row in frame.iterrows():
        result = rag.query(row["question"], top_k=5)
        samples.append({"question": row["question"], "contexts": [source["content"] for source in result["sources"]], "answer": result["answer"], "ground_truth": row["ground_truth"]})
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall, answer_correctness]
    result = evaluate(Dataset.from_list(samples), metrics=metrics, llm=ChatOllama(model=args.llm_model, temperature=0), embeddings=OllamaEmbeddings(model=args.embedding_model))
    print(result)
    output = result.to_pandas()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.badcases.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False, encoding="utf-8-sig")
    names = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"]
    badcases = output[(output[names] < 0.6).any(axis=1)]
    badcases.to_csv(args.badcases, index=False, encoding="utf-8-sig")
    print(f"Bad cases: {len(badcases)} -> {args.badcases.resolve()}")


if __name__ == "__main__":
    main()
