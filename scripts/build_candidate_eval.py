"""Build a deterministic, human-review-pending evaluation candidate set."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.vector_store_v2 import ChromaV2Store


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default="artifacts/service_v2/representative_vector_db")
    parser.add_argument("--collection", default="representative_student_handbook_v2")
    parser.add_argument("--output", default="eval/cases_preliminary.json")
    parser.add_argument("--max-positive", type=int, default=40)
    parser.add_argument("--review-markdown", default=None)
    args = parser.parse_args()

    store = ChromaV2Store(args.index, args.collection)
    raw = store.collection.get(limit=100)
    try:
        ids = raw.get("ids", [])
        documents = raw.get("documents", [])
        metadatas = raw.get("metadatas", [])
        cases = []
        types = ["fact", "rule_or_number", "synonym", "chapter_location", "partial_relevance"]
        positive_count = 0
        for index, (chunk_id, content, metadata) in enumerate(zip(ids, documents, metadatas)):
            page = metadata.get("pageStart", "unknown")
            excerpt = (content or "").strip()[:500]
            anchor = " ".join(excerpt.split())[:28] or "该段内容"
            for variant in range(3):
                if positive_count >= args.max_positive:
                    break
                cases.append({
                    "id": f"candidate-{index + 1:02d}-{variant + 1}",
                    "question": f"学生手册中关于“{anchor}”的规定是什么？（候选变体 {variant + 1}）",
                    "expectedAnswer": "待人工审核",
                    "expectedSource": metadata.get("source"),
                    "expectedPage": page,
                    "expectedPages": metadata.get("pages") or (list(range(int(metadata.get("pageStart", page)), int(metadata.get("pageEnd", page)) + 1)) if str(page).isdigit() and str(metadata.get("pageEnd", page)).isdigit() else [page]),
                    "expectedDocumentId": metadata.get("documentId"),
                    "expectedChunkIds": [chunk_id],
                    "expectedNoAnswer": False,
                    "questionType": types[(index + variant) % len(types)],
                    "evidenceText": excerpt,
                    "reviewStatus": "Pending Human Review",
                    "reviewNotes": "请人工核对问题、答案、Chunk、页码和是否需要多证据。",
                })
                positive_count += 1
            if positive_count >= args.max_positive:
                break
        for index in range(5):
            cases.append({
                "id": f"out-of-scope-{index + 1:02d}",
                "question": f"请回答知识库外测试问题 {index + 1}：某个未收录外部事实是什么？",
                "expectedAnswer": "应拒答",
                "expectedSource": None,
                "expectedPage": None,
                "expectedPages": [],
                "expectedDocumentId": None,
                "expectedChunkIds": [],
                "expectedNoAnswer": True,
                "questionType": "out_of_scope",
                "evidenceText": "",
                "reviewStatus": "Pending Human Review",
                "reviewNotes": "请人工确认该问题确实超出当前索引覆盖范围。",
            })
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"datasetStatus": "Preliminary", "cases": cases}, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.review_markdown:
            review = ["# 人工审核候选题", "", "状态：Pending Human Review / Preliminary", ""]
            for case in cases:
                review.extend([
                    f"## {case['id']}",
                    f"- 问题：{case['question']}",
                    f"- 建议答案：{case['expectedAnswer']}",
                    f"- 文档：{case.get('expectedDocumentId') or '无'}",
                    f"- 页面：{case.get('expectedPages') or '无'}",
                    f"- Chunk：{', '.join(case.get('expectedChunkIds') or []) or '无'}",
                    f"- 证据片段：{case.get('evidenceText') or '无'}",
                    f"- 审核备注：{case.get('reviewNotes', '')}",
                    "- 人工结论：____________________",
                    "",
                ])
            Path(args.review_markdown).write_text("\n".join(review), encoding="utf-8")
        print(json.dumps({"output": str(output), "caseCount": len(cases), "datasetStatus": "Preliminary"}, ensure_ascii=False))
    finally:
        if hasattr(store.client, "_system"):
            try:
                store.client._system.stop()
            except (AttributeError, RuntimeError):
                pass


if __name__ == "__main__":
    main()
