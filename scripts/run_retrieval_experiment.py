"""Run a bounded Vector vs Hybrid experiment on one V2 snapshot."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.embedding import OllamaEmbedding
from src.evaluation import evaluate_retrieval, load_cases
from src.retrieval import BM25Retriever, HybridRetriever
from src.vector_store_v2 import ChromaV2Store
from src.retriever_router import V2VectorRetriever


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="eval/cases_preliminary.json")
    parser.add_argument("--index", default="artifacts/service_v2/representative_vector_db")
    parser.add_argument("--collection", default="representative_student_handbook_v2")
    parser.add_argument("--output", default="eval/retrieval_experiment_preliminary.json")
    args = parser.parse_args()

    cases = load_cases(args.cases)
    store = ChromaV2Store(args.index, args.collection)
    raw = store.collection.get(limit=100)
    chunks = [{"content": content, "metadata": metadata, "chunkId": chunk_id}
              for chunk_id, content, metadata in zip(raw["ids"], raw["documents"], raw["metadatas"])]
    embedder = OllamaEmbedding(model_name="bge-m3:latest", max_retries=0, sleep_sec=0)
    vector = V2VectorRetriever(store, embedder)
    bm25 = BM25Retriever(chunks)
    hybrid = HybridRetriever(bm25, lambda query, top_k: vector.retrieve(query, top_k))
    outputs = {"vector_only": {}, "hybrid": {}}
    timings = {"vector_only": {}, "hybrid": {}}
    try:
        for case in cases:
            query = case["question"]
            started = time.perf_counter()
            vector_results = vector.retrieve(query, top_k=5)
            vector_elapsed = time.perf_counter() - started
            started = time.perf_counter()
            hybrid_results = hybrid.retrieve(query, top_k=5)
            hybrid_elapsed = time.perf_counter() - started
            outputs["vector_only"][case["id"]] = vector_results
            outputs["hybrid"][case["id"]] = hybrid_results
            timings["vector_only"][case["id"]] = round(vector_elapsed, 4)
            timings["hybrid"][case["id"]] = round(hybrid_elapsed, 4)
        report = {
            "datasetStatus": "Preliminary",
            "indexPath": args.index,
            "collection": args.collection,
            "embeddingModel": "bge-m3:latest",
            "chunkCount": len(chunks),
            "reranker": {"status": "unavailable", "reason": "local model returned no numeric score"},
            "strategies": {},
        }
        for strategy, results in outputs.items():
            evaluation = evaluate_retrieval(cases, results)
            grouped = {}
            for case in cases:
                group = case.get("questionType", "unspecified")
                grouped.setdefault(group, []).append(case)
            grouped_summary = {}
            for group, group_cases in grouped.items():
                group_results = {case["id"]: results.get(case["id"], []) for case in group_cases}
                grouped_summary[group] = evaluate_retrieval(group_cases, group_results)["summary"]
            report["strategies"][strategy] = {
                "summary": evaluation["summary"],
                "summaryByQuestionType": grouped_summary,
                "failures": evaluation["failures"],
                "timingsSeconds": timings[strategy],
                "results": results,
            }
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({k: v["summary"] for k, v in report["strategies"].items()}, ensure_ascii=False, indent=2))
    finally:
        if hasattr(store.client, "_system"):
            try:
                store.client._system.stop()
            except (AttributeError, RuntimeError):
                pass


if __name__ == "__main__":
    main()
