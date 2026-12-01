"""Generate a small Ragas test set from preprocessed handbook blocks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=Path, default=PROJECT_ROOT / "data" / "processed" / "student_handbook_blocks.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eval-output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=3)
    parser.add_argument("--llm-model", default="qwen2.5:7b-instruct-q4_K_M")
    parser.add_argument("--embedding-model", default="bge-m3")
    args = parser.parse_args()

    import nest_asyncio
    from langchain_core.documents import Document
    from langchain_ollama import ChatOllama, OllamaEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.testset import TestsetGenerator
    from ragas.testset.synthesizers import default_query_distribution

    nest_asyncio.apply()
    if not args.blocks.is_file():
        raise FileNotFoundError(f"blocks file does not exist: {args.blocks.resolve()}")
    raw_blocks = json.loads(args.blocks.read_text(encoding="utf-8"))
    docs = [Document(page_content=content, metadata=block.get("metadata", {})) for block in raw_blocks if (content := str(block.get("content", "")).strip())]
    print(f"Loaded document blocks: {len(docs)}")

    generator_llm = LangchainLLMWrapper(ChatOllama(model=args.llm_model, temperature=0.1, format="json", num_ctx=4096))
    generator = TestsetGenerator(llm=generator_llm, embedding_model=LangchainEmbeddingsWrapper(OllamaEmbeddings(model=args.embedding_model)))
    frame = generator.generate_with_langchain_docs(docs, testset_size=args.size, query_distribution=default_query_distribution(generator_llm)).to_pandas()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.eval_output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False, encoding="utf-8-sig")
    frame[["question", "ground_truth"]].to_csv(args.eval_output, index=False, encoding="utf-8-sig")
    print(f"Test set: {args.output.resolve()}")
    print(f"Evaluation input: {args.eval_output.resolve()}")


if __name__ == "__main__":
    main()
