import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src import pipeline
from src.document_ingestion import build_page_aware_chunks, document_id_for
from src.parser import pdf_ocr
from src.preprocess import preprocess_page_blocks
from src.splitter import HierarchicalTextSplitter


class FakeOcr:
    def predict(self, image, **kwargs):
        return [{
            "rec_texts": [f"OCR_PAGE_{int(image[0, 0, 0])}"],
            "rec_scores": [0.99],
            "rec_polys": [[[0, 0], [1, 0], [1, 1], [0, 1]]],
            "rec_boxes": [[0, 0, 1, 1]],
        }]


class DocumentIngestionTests(unittest.TestCase):
    def test_page_cleaning_preserves_page_and_parser_type(self):
        blocks = preprocess_page_blocks([
            {"page": 3, "content": "学生手册\n第一章 总则\n第一条 内容", "type": "text"},
        ])
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]["page"], 3)
        self.assertEqual(blocks[0]["parserType"], "text")
        self.assertNotIn("学生手册\n", blocks[0]["content"])

    def test_non_contiguous_ocr_pages_keep_their_mapping(self):
        calls = []

        def fake_convert(path, first_page, last_page, **_kwargs):
            calls.append((first_page, last_page))
            image = np.full((80, 120, 3), 255, dtype=np.uint8)
            image[0, 0, 0] = first_page
            image[20:30, 20:100] = 0
            return [image]

        with patch.object(pdf_ocr, "convert_from_path", side_effect=fake_convert), \
                patch.object(pdf_ocr, "ocr_engine", FakeOcr()), \
                patch.object(pdf_ocr, "ocr_engine_major_version", 3, create=True), \
                patch.object(pdf_ocr.np, "array", side_effect=lambda image: image):
            blocks = pdf_ocr.ocr_pdf_spec_pages("fixture.pdf", [2, 5, 8])

        self.assertEqual(calls, [(2, 2), (5, 5), (8, 8)])
        self.assertEqual([b["page"] for b in blocks], [2, 5, 8])
        self.assertEqual([b["content"] for b in blocks], [
            "OCR_PAGE_2", "OCR_PAGE_5", "OCR_PAGE_8"
        ])

    def test_cross_page_structure_and_metadata(self):
        chunks = build_page_aware_chunks([
            {"page": 1, "content": "第一章 总则\n第一条 本条内容", "type": "text"},
            {"page": 2, "content": "继续说明本条内容。", "type": "ocr", "ocrStatus": "success"},
        ], file_name="handbook.pdf", document_hash="abc")

        self.assertEqual(len(chunks), 2)
        chunk = next(item for item in chunks if item["metadata"]["article"])
        self.assertEqual(chunk["metadata"]["pageStart"], 1)
        self.assertEqual(chunk["metadata"]["pageEnd"], 2)
        self.assertEqual(chunk["metadata"]["fileName"], "handbook.pdf")
        self.assertEqual(chunk["metadata"]["documentId"], document_id_for("handbook.pdf", "abc"))
        self.assertEqual(chunk["metadata"]["chunkId"], chunk["chunkId"])
        self.assertTrue(chunk["chunkHash"])

    def test_sparse_pages_do_not_create_phantom_page_range(self):
        chunks = build_page_aware_chunks([
            {"page": 1, "content": "封面信息", "type": "text"},
            {"page": 10, "content": "正文内容", "type": "text"},
            {"page": 87, "content": "补考及格课程按实得成绩记载。", "type": "text"},
        ], file_name="handbook.pdf", document_hash="sparse")

        self.assertEqual(
            [(item["metadata"]["pageStart"], item["metadata"]["pageEnd"])
             for item in chunks],
            [(1, 1), (10, 10), (87, 87)],
        )
        self.assertEqual(
            [item["metadata"]["pages"] for item in chunks],
            [[1], [10], [87]],
        )

    def test_parent_child_ids_are_stable_and_correct(self):
        splitter = HierarchicalTextSplitter(max_chunk_size=20)
        first = splitter.split_text("第一章 总则\n第一条 " + "这是一个很长的句子。" * 5)
        second = splitter.split_text("第一章 总则\n第一条 " + "这是一个很长的句子。" * 5)
        self.assertEqual([b["id"] for b in first], list(range(len(first))))
        self.assertEqual([b["id"] for b in second], list(range(len(second))))
        parent_ids = {b["id"] for b in first if b["parent_id"] is None}
        for child in first:
            if child["parent_id"] is not None:
                self.assertIn(child["parent_id"], parent_ids)

    def test_v2_pipeline_entry_requires_pages_and_writes_only_requested_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "v2" / "chunks.json"
            with patch.object(pipeline, "smart_parse_pdf_pages", return_value=[
                {"page": 2, "content": "第一章 总则\n第一条 测试内容", "type": "text"},
            ]):
                chunks = pipeline.ingest_pdf_v2(
                    "fixture.pdf",
                    page_numbers=[2],
                    out_chunks_path=output,
                )
            self.assertTrue(output.exists())
            self.assertEqual(chunks[0]["metadata"]["pageStart"], 2)
            with self.assertRaises(ValueError):
                pipeline.ingest_pdf_v2("fixture.pdf", page_numbers=[])


if __name__ == "__main__":
    unittest.main()
