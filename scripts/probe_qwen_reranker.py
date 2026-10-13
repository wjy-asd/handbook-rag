"""Probe the local Ollama model without treating generation as reranking."""
from __future__ import annotations

import json
import time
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
    cases = [
        ("What is the capital of China?", "The capital of China is Beijing."),
        ("What is the capital of China?", "The library closes at nine in the evening."),
        ("What is the capital of China?", "Beijing is the capital city of China and is located in northern China."),
    ]
    outputs = []
    for query, document in cases:
        started = time.perf_counter()
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "sam860/qwen3-reranker:0.6b-Q8_0",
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
    print(json.dumps(outputs, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
