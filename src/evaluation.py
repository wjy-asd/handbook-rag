"""Deterministic retrieval evaluation utilities.

This module evaluates supplied retrieval outputs only. It never calls an LLM
and deliberately does not manufacture answers, sources or ground truth.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


class EvaluationDataError(ValueError):
    pass


REQUIRED_CASE_FIELDS = {"id", "question", "expectedChunkIds", "expectedNoAnswer"}


def validate_cases(cases: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    validated = []
    seen = set()
    for case in cases:
        missing = REQUIRED_CASE_FIELDS - set(case)
        if missing:
            raise EvaluationDataError(f"样本 {case.get('id')}: 缺少字段 {sorted(missing)}")
        if case["id"] in seen:
            raise EvaluationDataError(f"重复样本 ID: {case['id']}")
        if not isinstance(case["expectedChunkIds"], list):
            raise EvaluationDataError(f"样本 {case['id']}: expectedChunkIds 必须是列表")
        if not isinstance(case["expectedNoAnswer"], bool):
            raise EvaluationDataError(f"样本 {case['id']}: expectedNoAnswer 必须是布尔值")
        seen.add(case["id"])
        validated.append(case)
    return validated


def load_cases(path: str | Path) -> List[Dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("cases")
    if not isinstance(data, list):
        raise EvaluationDataError("评估文件必须是 JSON 数组或包含 cases 数组的对象")
    return validate_cases(data)


def _retrieved_id(item: Any) -> str:
    if isinstance(item, str):
        return item
    return str(item.get("chunkId") or item.get("id"))


def _metric_at_k(expected: set, retrieved: Sequence[Any], k: int) -> tuple[float, float]:
    top = [_retrieved_id(item) for item in retrieved[:k]]
    relevant_count = len(expected.intersection(top))
    hit = 1.0 if relevant_count else 0.0
    recall = relevant_count / len(expected) if expected else 0.0
    return hit, recall


def evaluate_retrieval(
        cases: Sequence[Dict[str, Any]],
        results: Dict[str, Sequence[Any]],
        ks: Sequence[int] = (1, 3, 5),
) -> Dict[str, Any]:
    cases = validate_cases(cases)
    rows = []
    failures = []
    metric_values: Dict[str, List[float]] = {f"hit@{k}": [] for k in ks}
    metric_values.update({f"recall@{k}": [] for k in ks})
    metric_values["mrr"] = []
    no_answer_total = 0
    no_answer_correct = 0

    for case in cases:
        case_id = case["id"]
        retrieved = list(results.get(case_id, []))
        expected = set(case["expectedChunkIds"])
        if case["expectedNoAnswer"]:
            no_answer_total += 1
            if not retrieved:
                no_answer_correct += 1
            rows.append({"id": case_id, "retrievedCount": len(retrieved), "noAnswerCorrect": not retrieved})
            continue
        ranks = [_retrieved_id(item) for item in retrieved]
        reciprocal_rank = 0.0
        for index, chunk_id in enumerate(ranks, start=1):
            if chunk_id in expected:
                reciprocal_rank = 1.0 / index
                break
        row = {"id": case_id, "retrievedChunkIds": ranks, "reciprocalRank": reciprocal_rank}
        for k in ks:
            hit, recall = _metric_at_k(expected, retrieved, k)
            row[f"hit@{k}"] = hit
            row[f"recall@{k}"] = recall
            metric_values[f"hit@{k}"].append(hit)
            metric_values[f"recall@{k}"].append(recall)
        metric_values["mrr"].append(reciprocal_rank)
        if reciprocal_rank == 0.0:
            failures.append({
                "id": case_id,
                "question": case["question"],
                "expectedChunkIds": sorted(expected),
                "retrievedChunkIds": ranks,
                "failureReason": "expected evidence not retrieved",
            })
        rows.append(row)

    summary = {
        key: (sum(values) / len(values) if values else None)
        for key, values in metric_values.items()
    }
    summary["noAnswerAccuracy"] = (
        no_answer_correct / no_answer_total if no_answer_total else None
    )
    return {"summary": summary, "rows": rows, "failures": failures}


def write_report(report: Dict[str, Any], path: str | Path) -> None:
    Path(path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
