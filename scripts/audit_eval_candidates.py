"""Audit candidate evaluation questions without changing review labels."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


def normalise(text: str) -> str:
    return re.sub(r"\s+", "", text or "").lower()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="eval/cases_5pages_preliminary_v2.json")
    parser.add_argument("--output", default="eval/cases_5pages_audit.json")
    parser.add_argument("--checklist", default="eval/cases_5pages_audit.md")
    args = parser.parse_args()
    payload = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    cases = payload["cases"]
    exact_counts = Counter(normalise(item["question"]) for item in cases)
    template_counts = Counter(re.sub(r"（候选变体\s*\d+）", "（候选变体）", item["question"]) for item in cases)
    rows = []
    for item in cases:
        question = item["question"]
        evidence = item.get("evidenceText", "")
        anchor_match = re.search(r"关于“(.+?)”的规定", question)
        anchor = anchor_match.group(1) if anchor_match else ""
        rows.append({
            "id": item["id"],
            "question": question,
            "questionType": item.get("questionType"),
            "reviewStatus": item.get("reviewStatus"),
            "exactDuplicate": exact_counts[normalise(question)] > 1,
            "templateSignatureCount": template_counts[re.sub(r"（候选变体\s*\d+）", "（候选变体）", question)],
            "anchorLength": len(anchor),
            "anchorAppearsInEvidence": bool(anchor and normalise(anchor) in normalise(evidence)),
            "labelLeakage": any(token in question for token in item.get("expectedChunkIds", [])),
            "evidencePreview": evidence[:240],
            "expectedChunkIds": item.get("expectedChunkIds", []),
            "expectedPages": item.get("expectedPages", []),
        })
    report = {
        "datasetStatus": payload.get("datasetStatus"),
        "caseCount": len(cases),
        "exactDuplicateCount": sum(count - 1 for count in exact_counts.values() if count > 1),
        "templateSignatureGroups": {key: value for key, value in template_counts.items() if value > 1},
        "anchorLeakageCount": sum(row["anchorAppearsInEvidence"] for row in rows),
        "chunkIdLabelLeakageCount": sum(row["labelLeakage"] for row in rows),
        "pendingHumanReviewCount": sum(row["reviewStatus"] != "Human Validated" for row in rows),
        "findings": [
            "正例问题使用真实 Chunk 短语作为锚点，适合检索管线冒烟，不足以代表自然语言问法。",
            "每个正例的锚点都出现在 evidenceText 中，存在模板泄漏；人工审核时应改写为不复述原文的问法。",
            "当前报告未修改 reviewStatus，不能替代人工 Ground Truth。",
        ],
        "rows": rows,
    }
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 评估题人工审核清单", "", f"数据集状态：{report['datasetStatus']}",
             f"题数：{report['caseCount']}", f"精确重复问题数：{report['exactDuplicateCount']}",
             f"锚点出现在证据中的题数：{report['anchorLeakageCount']}",
             f"Chunk ID 标签泄漏题数：{report['chunkIdLabelLeakageCount']}",
             f"待人工审核题数：{report['pendingHumanReviewCount']}", ""]
    lines.extend([f"- {finding}" for finding in report["findings"]])
    lines.append("")
    for row in rows:
        lines.extend([f"## {row['id']}", f"- 问题：{row['question']}",
                      f"- 类型：{row['questionType']}", f"- Chunk：{', '.join(row['expectedChunkIds']) or '无'}",
                      f"- 页面：{row['expectedPages'] or '无'}", f"- 证据：{row['evidencePreview']}",
                      f"- 模板组大小：{row['templateSignatureCount']}",
                      f"- 锚点在证据中：{row['anchorAppearsInEvidence']}",
                      "- 人工改写问题：____________________", "- 人工确认答案：____________________",
                      "- 人工确认来源/页码：____________________", ""])
    Path(args.checklist).write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("caseCount", "exactDuplicateCount", "anchorLeakageCount", "chunkIdLabelLeakageCount", "pendingHumanReviewCount")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
