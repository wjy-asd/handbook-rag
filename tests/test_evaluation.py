import tempfile
import unittest
from pathlib import Path

from src.evaluation import EvaluationDataError, evaluate_retrieval, load_cases


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.cases = [
            {
                "id": "q1",
                "question": "问题一",
                "expectedAnswer": "人工填写",
                "expectedSource": "handbook.pdf",
                "expectedPage": 1,
                "expectedChunkIds": ["c1", "c2"],
                "expectedNoAnswer": False,
            },
            {
                "id": "q2",
                "question": "问题二",
                "expectedChunkIds": [],
                "expectedNoAnswer": True,
            },
        ]

    def test_hit_recall_mrr_and_no_answer_are_distinct(self):
        report = evaluate_retrieval(
            self.cases,
            {"q1": [{"chunkId": "other"}, {"chunkId": "c2"}], "q2": []},
        )
        self.assertEqual(report["summary"]["hit@1"], 0.0)
        self.assertEqual(report["summary"]["hit@3"], 1.0)
        self.assertEqual(report["summary"]["recall@3"], 0.5)
        self.assertEqual(report["summary"]["mrr"], 0.5)
        self.assertEqual(report["summary"]["noAnswerAccuracy"], 1.0)
        self.assertEqual(len(report["failures"]), 0)

    def test_failure_analysis_records_miss(self):
        report = evaluate_retrieval(self.cases[:1], {"q1": [{"chunkId": "other"}]})
        self.assertEqual(report["failures"][0]["failureReason"], "expected evidence not retrieved")
        self.assertEqual(report["failures"][0]["expectedChunkIds"], ["c1", "c2"])

    def test_dataset_validation_rejects_missing_fields_and_duplicates(self):
        with self.assertRaises(EvaluationDataError):
            evaluate_retrieval([{"id": "bad"}], {})
        with self.assertRaises(EvaluationDataError):
            evaluate_retrieval(self.cases + [dict(self.cases[0])], {})

    def test_json_loader_accepts_cases_wrapper(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.json"
            path.write_text('{"cases": ' + __import__("json").dumps(self.cases) + '}', encoding="utf-8")
            self.assertEqual(len(load_cases(path)), 2)


if __name__ == "__main__":
    unittest.main()
