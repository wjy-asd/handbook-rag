"""Evaluate saved retrieval outputs without invoking models or databases."""
import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import evaluate_retrieval, load_cases, write_report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True, help="人工核验的 JSON 测试集")
    parser.add_argument("--results", required=True, help="按问题 ID 映射到检索结果的 JSON")
    parser.add_argument("--output", required=True, help="评估报告输出路径")
    args = parser.parse_args()
    cases = load_cases(args.cases)
    with open(args.results, "r", encoding="utf-8") as handle:
        results = json.load(handle)
    report = evaluate_retrieval(cases, results)
    write_report(report, args.output)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
