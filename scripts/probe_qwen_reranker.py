"""Probe the local Ollama model without treating generation as reranking."""
from __future__ import annotations

import json
import time
import requests


PROMPT = '''<|im_start|>system
Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>
<|im_start|>user
<Instruct>: Given a web search query, retrieve relevant passages that answer the query

<Query>: What is the capital of China?

<Document>: The capital of China is Beijing.<|im_end|>
<|im_start|>assistant
<think>

</think>

'''


def main() -> None:
    started = time.perf_counter()
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "sam860/qwen3-reranker:0.6b-Q8_0",
            "prompt": PROMPT,
            "raw": True,
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "num_predict": 1},
            "logprobs": True,
            "top_logprobs": 20,
        },
        timeout=90,
    )
    print(json.dumps({
        "statusCode": response.status_code,
        "elapsedSeconds": round(time.perf_counter() - started, 3),
        "response": response.json(),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
