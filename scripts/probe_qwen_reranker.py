"""Probe the local Ollama model without treating generation as reranking."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
import requests


PREFIX = '''<|im_start|>system
Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>
<|im_start|>user
<Instruct>: Given a web search query, retrieve relevant passages that answer the query
'''


def build_prompt(query: str, document: str) -> str:
    return (
        PREFIX
        + f"\n<Query>: {query}\n\n<Document>: {document}<|im_end|>\n"
        + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.getenv("RAG_OLLAMA_RERANK_MODEL"))
    parser.add_argument("--base-url", default=os.getenv(
        "OLLAMA_BASE_URL", "http://127.0.0.1:11434"
    ))
    parser.add_argument("--output")
    args = parser.parse_args()
    if not args.model:
        parser.error("--model or RAG_OLLAMA_RERANK_MODEL is required")
    cases = [
        ("What is the capital of China?", "The capital of China is Beijing."),
        ("What is the capital of China?", "The library closes at nine in the evening."),
        ("What is the capital of China?", "Beijing is the capital city of China and is located in northern China."),
    ]
    outputs = []
    for query, document in cases:
        started = time.perf_counter()
        response = requests.post(
            f"{args.base_url.rstrip('/')}/api/generate",
            json={
                "model": args.model,
                "prompt": build_prompt(query, document),
                "raw": True,
                "stream": False,
                "think": False,
                "options": {"temperature": 0, "num_predict": 1},
                "logprobs": True,
                "top_logprobs": 20,
            },
            timeout=90,
        )
        outputs.append({
            "query": query,
            "document": document,
            "statusCode": response.status_code,
            "elapsedSeconds": round(time.perf_counter() - started, 3),
            "response": response.json(),
        })
    serialized = json.dumps(outputs, ensure_ascii=False, indent=2)
    if args.output:
        output = Path(args.output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized, encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
