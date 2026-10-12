import unittest

from src.faithfulness import evaluate_answer_grounding, split_claims


class FaithfulnessTests(unittest.TestCase):
    def setUp(self):
        self.chunk = {"chunkId": "c1", "content": "中华人民共和国公民有受教育的权利和义务。"}

    def test_supported_claim_requires_valid_citation(self):
        result = evaluate_answer_grounding("公民有受教育的权利和义务。", [self.chunk], ["c1"])
        self.assertEqual(result["overallStatus"], "supported")
        self.assertTrue(result["provenanceValid"])

    def test_unsupported_claim_is_not_promoted_to_supported(self):
        result = evaluate_answer_grounding("学校必须提供免费住宿。", [self.chunk], ["c1"])
        self.assertEqual(result["overallStatus"], "insufficient_evidence")
        self.assertIn("学校必须提供免费住宿", result["unsupportedClaims"])

    def test_forged_citation_is_insufficient(self):
        result = evaluate_answer_grounding("公民有受教育的权利。", [self.chunk], ["forged"])
        self.assertEqual(result["overallStatus"], "insufficient_evidence")
        self.assertFalse(result["provenanceValid"])

    def test_claim_split(self):
        self.assertEqual(split_claims("甲。乙！"), ["甲", "乙"])


if __name__ == "__main__":
    unittest.main()
