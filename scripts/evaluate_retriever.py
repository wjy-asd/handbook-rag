"""Evaluate saved retrieval outputs without invoking models or databases."""
import argparse
import json

from src.evaluation import evaluate_retrieval, load_cases, write_report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True, help="人工核验的 JSON 测试集")
    parser.add_argument("--results", required=True, help="按问题 ID 映射到检索结果的 JSON")
    parser.add_argument("--output", required=True, help="评估报告输出路径")
    args = parser.parse_args()
    cases = load_cases(args.cases)
    results = json.loads(open(args.results, "r", encoding="utf-8").read())
    report = evaluate_retrieval(cases, results)
    write_report(report, args.output)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
