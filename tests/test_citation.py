import unittest

from src.citation import build_citations, resolve_citation_ids, validate_answer_citations, validate_citations


class CitationTests(unittest.TestCase):
    def setUp(self):
        self.chunk = {
            "content": "制度内容",
            "metadata": {
                "documentId": "doc-1",
                "chunkId": "chunk-1",
                "fileName": "handbook.pdf",
                "source": "handbook.pdf",
                "pageStart": 12,
                "pageEnd": 13,
            },
        }

    def test_build_and_validate_real_context_citation(self):
        citations = build_citations([self.chunk])
        valid, reason = validate_citations(citations, [self.chunk])
        self.assertTrue(valid)
        self.assertEqual(reason, "ok")
        self.assertEqual(citations[0]["pageStart"], 12)
        self.assertEqual(citations[0]["documentName"], "handbook.pdf")
        self.assertEqual(citations[0]["evidenceText"], "制度内容")
        self.assertEqual(citations[0]["previewType"], "pdf_page")

    def test_missing_metadata_is_not_presented_as_valid_citation(self):
        chunk = {"content": "旧索引内容", "metadata": {"page": 12}}
        citations = build_citations([chunk])
        valid, reason = validate_citations(citations, [chunk])
        self.assertFalse(valid)
        self.assertEqual(reason, "no_valid_citations")

    def test_citation_from_unrelated_chunk_is_rejected(self):
        citation = build_citations([self.chunk])[0]
        citation["chunkId"] = "not-in-context"
        valid, reason = validate_citations([citation], [self.chunk])
        self.assertFalse(valid)
        self.assertEqual(reason, "citation_chunk_not_in_context")

    def test_post_generation_validates_chunk_reference(self):
        citations = build_citations([self.chunk])
        valid, reason = validate_answer_citations(
            "答案 [chunkId=chunk-1]",
            citations,
        )
        self.assertTrue(valid)
        self.assertEqual(reason, "verified_provenance_only")

    def test_post_generation_marks_unreferenced_answer_as_candidate_only(self):
        citations = build_citations([self.chunk])
        valid, reason = validate_answer_citations("没有结构化引用", citations)
        self.assertFalse(valid)
        self.assertEqual(reason, "candidate_sources_only")

    def test_post_generation_rejects_forged_chunk_reference(self):
        citations = build_citations([self.chunk])
        valid, reason = validate_answer_citations("答案 [chunkId=forged]", citations)
        self.assertFalse(valid)
        self.assertEqual(reason, "answer_citation_not_in_context")

    def test_structured_citation_ids_are_validated_without_text_tags(self):
        citations = build_citations([self.chunk])
        valid, reason = validate_answer_citations(
            "答案文本", citations, ["chunk-1"]
        )
        self.assertTrue(valid)
        self.assertEqual(reason, "verified_provenance_only")

    def test_model_copied_location_suffix_is_normalized_and_revalidated(self):
        citations = build_citations([self.chunk])
        resolved = resolve_citation_ids(["chunk-1; 来源页集合=[12]"], citations)
        self.assertEqual(resolved, ["chunk-1"])
        valid, reason = validate_answer_citations("答案文本", citations, resolved)
        self.assertTrue(valid)
        self.assertEqual(reason, "verified_provenance_only")

    def test_unique_long_model_id_suffix_is_resolved_to_canonical_id(self):
        citations = [{**build_citations([self.chunk])[0], "chunkId": "doc-1:12345678"}]
        self.assertEqual(resolve_citation_ids(["12345678"], citations), ["doc-1:12345678"])

    def test_structured_model_id_trailing_punctuation_is_tolerated(self):
        citations = build_citations([self.chunk])
        self.assertEqual(resolve_citation_ids(["chunk-1;"], citations), ["chunk-1"])


if __name__ == "__main__":
    unittest.main()
