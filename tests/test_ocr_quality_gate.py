import unittest
import tempfile
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.document_ingestion import build_page_aware_chunks
from src.document_manager import DocumentManager
from src.ocr_quality import (
    OCR_PAGE_STATUSES,
    classify_ocr_page,
    summarize_page_gate,
)
from src.parser import pdf_ocr
from src.vector_store_v2 import ChromaV2Store
from scripts import tesseract_import


def white_page(height=240, width=320):
    return np.full((height, width, 3), 255, dtype=np.uint8)


def text_page(value=0, height=240, width=320):
    image = white_page(height, width)
    image[60:72, 40:280] = value
    image[90:102, 40:240] = value
    return image


def record(text="正常中文内容", score=0.92, order=0):
    return {
        "text": text,
        "score": score,
        "box": [[40, 60], [280, 60], [280, 72], [40, 72]],
        "polygon": [[40, 60], [280, 60], [280, 72], [40, 72]],
        "boundingBox": [40, 60, 280, 72],
        "order": order,
    }


class OCRQualityClassificationTests(unittest.TestCase):
    def test_all_five_page_states_are_declared(self):
        self.assertEqual(
            OCR_PAGE_STATUSES,
            {"success", "blank", "ocr_empty_nonblank", "low_quality", "failed"},
        )

    def test_pure_white_page_is_blank(self):
        result = classify_ocr_page(white_page(), [])
        self.assertEqual(result["status"], "blank")
        self.assertFalse(result["admitted"])

    def test_sparse_isolated_scan_noise_can_still_be_confirmed_blank(self):
        image = white_page(600, 800)
        points = [(20, 20), (100, 400), (250, 50), (500, 700), (350, 300)]
        for row, column in points:
            image[row, column] = 0
        result = classify_ocr_page(image, [])
        self.assertEqual(result["status"], "blank")

    def test_light_text_is_not_misclassified_as_blank(self):
        result = classify_ocr_page(text_page(value=238), [])
        self.assertEqual(result["status"], "ocr_empty_nonblank")

    def test_nonblank_page_with_empty_ocr_is_not_blank(self):
        result = classify_ocr_page(text_page(), [])
        self.assertEqual(result["status"], "ocr_empty_nonblank")

    def test_normal_chinese_page_is_success(self):
        result = classify_ocr_page(text_page(), [record("社会主义法治教育")])
        self.assertEqual(result["status"], "success")
        self.assertTrue(result["admitted"])

    def test_coherent_low_confidence_text_is_not_rejected_by_score_alone(self):
        result = classify_ocr_page(text_page(), [record("学生应当遵守学校规章制度", 0.38)])
        self.assertEqual(result["status"], "success")

    def test_high_confidence_obvious_gibberish_is_low_quality(self):
        result = classify_ocr_page(text_page(), [record("�������", 0.99)])
        self.assertEqual(result["status"], "low_quality")
        self.assertFalse(result["admitted"])

    def test_excessively_fragmented_records_are_low_quality(self):
        records = [record(char, 0.95, index) for index, char in enumerate("学学生生手手册册")]
        result = classify_ocr_page(text_page(), records)
        self.assertEqual(result["status"], "low_quality")

    def test_repeated_text_is_low_quality_even_with_high_confidence(self):
        result = classify_ocr_page(text_page(), [record("哈哈哈哈哈哈哈哈哈哈", 0.99)])
        self.assertEqual(result["status"], "low_quality")

    def test_invalid_image_is_failed_not_blank(self):
        result = classify_ocr_page(np.array([], dtype=np.uint8), [])
        self.assertEqual(result["status"], "failed")
        self.assertIn("image_analysis_failed", result["reasonCodes"])


class OCRQualityGateTests(unittest.TestCase):
    def test_only_success_ocr_pages_generate_chunks(self):
        blocks = [
            {"page": 1, "content": "第一章 总则\n第一条 正常内容", "type": "ocr", "ocrStatus": "success"},
            {"page": 2, "content": "", "type": "ocr", "ocrStatus": "blank"},
            {"page": 3, "content": "", "type": "ocr", "ocrStatus": "ocr_empty_nonblank"},
            {"page": 4, "content": "乱码内容", "type": "ocr", "ocrStatus": "low_quality"},
            {"page": 5, "content": "", "type": "ocr", "ocrStatus": "failed", "error": "boom"},
        ]
        report = {}
        chunks = build_page_aware_chunks(
            blocks, file_name="mixed.pdf", document_hash="mixed", gate_report=report
        )
        self.assertTrue(chunks)
        self.assertEqual(
            {chunk["metadata"]["pageStart"] for chunk in chunks}, {1}
        )
        self.assertEqual(report["statusCounts"], {
            "success": 1,
            "blank": 1,
            "ocr_empty_nonblank": 1,
            "low_quality": 1,
            "failed": 1,
        })
        self.assertEqual(report["acceptedPages"], [1])
        self.assertEqual(
            [item["page"] for item in report["interceptedPages"]], [2, 3, 4]
        )
        self.assertEqual([item["page"] for item in report["failedPages"]], [5])

    def test_ocr_block_without_status_is_fail_closed(self):
        report = summarize_page_gate([
            {"page": 7, "content": "未分类 OCR 文本", "type": "ocr"}
        ])
        self.assertEqual(report["statusCounts"]["failed"], 1)
        self.assertEqual(report["failedPages"][0]["reason"], "missing_ocr_status")

    def test_success_status_without_text_is_fail_closed(self):
        report = summarize_page_gate([
            {"page": 8, "content": "   ", "type": "ocr", "ocrStatus": "success"}
        ])
        self.assertEqual(report["statusCounts"]["failed"], 1)
        self.assertEqual(report["failedPages"][0]["reason"], "success_status_without_text")

    def test_one_render_failure_does_not_discard_other_pages(self):
        class Engine:
            def predict(self, image, **kwargs):
                return [{
                    "rec_texts": ["正常页面内容"],
                    "rec_scores": [0.95],
                    "rec_polys": [[[20, 20], [100, 20], [100, 30], [20, 30]]],
                    "rec_boxes": [[20, 20, 100, 30]],
                }]

        def render(path, first_page, last_page, **_kwargs):
            if first_page == 2:
                raise RuntimeError("render boom")
            return [text_page()]

        with patch.object(pdf_ocr, "convert_from_path", side_effect=render), \
                patch.object(pdf_ocr, "ocr_engine", Engine()), \
                patch.object(pdf_ocr, "ocr_engine_major_version", 3):
            blocks = pdf_ocr.ocr_pdf_spec_pages("mixed.pdf", [1, 2, 3])

        self.assertEqual(
            [block["ocrStatus"] for block in blocks],
            ["success", "failed", "success"],
        )
        self.assertEqual([block["page"] for block in blocks], [1, 2, 3])

    def test_rejected_pages_are_not_written_to_temporary_chroma(self):
        blocks = [
            {"page": 1, "content": "第一章 总则\n第一条 可索引内容", "type": "ocr", "ocrStatus": "success"},
            {"page": 2, "content": "不应索引的乱码", "type": "ocr", "ocrStatus": "low_quality"},
        ]
        chunks = build_page_aware_chunks(blocks, file_name="gate.pdf", document_hash="gate")
        with tempfile.TemporaryDirectory() as directory:
            store = ChromaV2Store(str(Path(directory) / "chroma"), "ocr_gate")
            try:
                store.upsert_chunks(chunks, [[1.0, 0.0] for _ in chunks])
                self.assertEqual(store.count(), len(chunks))
                self.assertEqual(
                    {item["pageStart"] for item in store.collection.get()["metadatas"]},
                    {1},
                )
            finally:
                if hasattr(store.client, "_system"):
                    try:
                        store.client._system.stop()
                    except (AttributeError, RuntimeError):
                        pass

    def test_text_parser_pages_remain_compatible(self):
        report = {}
        chunks = build_page_aware_chunks(
            [{"page": 9, "content": "第一章 总则\n第一条 文本层内容", "type": "text"}],
            file_name="text.pdf",
            gate_report=report,
        )
        self.assertTrue(chunks)
        self.assertEqual(report["acceptedTextPages"], [9])

    def test_failed_inference_block_preserves_page_source_and_reason(self):
        class BrokenEngine:
            def predict(self, image, **kwargs):
                raise RuntimeError("predict boom")

        image = text_page()
        with patch.object(pdf_ocr, "convert_from_path", return_value=[image]), \
                patch.object(pdf_ocr, "ocr_engine", BrokenEngine()), \
                patch.object(pdf_ocr, "ocr_engine_major_version", 3):
            block = pdf_ocr.ocr_pdf_spec_pages("sample.pdf", [10])[0]

        self.assertEqual(block["ocrStatus"], "failed")
        self.assertEqual(block["page"], 10)
        self.assertEqual(block["source"], "sample.pdf")
        self.assertIn("v3 inference", block["error"])
        self.assertFalse(block["ocrAdmitted"])

    def test_tesseract_adapter_also_assigns_explicit_gate_status(self):
        from PIL import Image

        image = Image.fromarray(text_page())

        def fake_run(arguments, **kwargs):
            Path(arguments[2]).with_suffix(".txt").write_text(
                "学生应当遵守学校规章制度", encoding="utf-8"
            )
            return SimpleNamespace(returncode=0, stderr="", stdout="")

        with patch.object(tesseract_import, "convert_from_path", return_value=[image]), \
                patch.object(tesseract_import.subprocess, "run", side_effect=fake_run):
            block = tesseract_import.ocr_pages(Path("fixture.pdf"), [3])[0]

        self.assertEqual(block["ocrStatus"], "success")
        self.assertTrue(block["ocrAdmitted"])

    def test_mixed_quality_import_reports_partial_and_indexes_success(self):
        class FakeStore:
            def __init__(self):
                self.upserts = []

            def upsert_chunks(self, chunks, embeddings):
                self.upserts.append((chunks, embeddings))

        class FakeEmbedder:
            def embed_documents(self, texts, chunk_ids=None):
                return [[1.0, 0.0] for _ in texts]

        class FourPagePdf:
            pages = [object(), object(), object(), object()]

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "service"
            pdf = Path(directory) / "mixed.pdf"
            pdf.write_bytes(b"mixed pdf fixture")
            store = FakeStore()
            manager = DocumentManager(
                str(root), store=store, embedder=FakeEmbedder(),
                max_pages=4, resume_jobs=False,
            )
            blocks = [
                {"page": 1, "content": "第一章 总则\n第一条 正常内容", "type": "ocr", "ocrStatus": "success"},
                {"page": 2, "content": "", "type": "ocr", "ocrStatus": "blank"},
                {"page": 3, "content": "异常碎片", "type": "ocr", "ocrStatus": "low_quality",
                 "ocrQuality": {"reason": "excessive_fragmentation"}},
                {"page": 4, "content": "", "type": "ocr", "ocrStatus": "failed",
                 "error": "predict boom"},
            ]
            with patch("pdfplumber.open", return_value=FourPagePdf()), \
                    patch("src.document_manager.smart_parse_pdf_pages", return_value=blocks):
                job = manager.create_pdf_import(pdf, "mixed.pdf")
                manager._workers[job["jobId"]].join(timeout=5)

            result = manager.get_import(job["jobId"])
            self.assertEqual(result["status"], "partial")
            self.assertEqual(result["progress"], {
                "processedPages": 4,
                "completedPages": 1,
                "interceptedPages": 2,
                "failedPages": 1,
                "totalPages": 4,
                "percent": 100.0,
            })
            self.assertEqual(result["pageQualitySummary"]["statusCounts"], {
                "success": 1,
                "blank": 1,
                "ocr_empty_nonblank": 0,
                "low_quality": 1,
                "failed": 1,
            })
            indexed_chunks = store.upserts[0][0]
            self.assertEqual(
                {item["metadata"]["pageStart"] for item in indexed_chunks}, {1}
            )

    def test_fastapi_health_ready_and_import_status_remain_available(self):
        with tempfile.TemporaryDirectory() as directory:
            class ApiManager:
                root = Path(directory) / "api_service"
                registry = {}
                jobs = {
                    "job-1": {
                        "jobId": "job-1",
                        "status": "partial",
                        "pageQualitySummary": {
                            "statusCounts": {"success": 1, "low_quality": 1}
                        },
                    }
                }

                def list_documents(self):
                    return []

                def list_imports(self):
                    return list(self.jobs.values())

                def get_import(self, job_id):
                    return self.jobs.get(job_id)

            ApiManager.root.mkdir(parents=True)
            sys.modules.pop("src.api", None)
            try:
                with patch("src.document_manager.DocumentManager", return_value=ApiManager()):
                    api = importlib.import_module("src.api")
                from fastapi.testclient import TestClient

                client = TestClient(api.create_app(ApiManager()))
                self.assertEqual(client.get("/health").json(), {"status": "ok"})
                self.assertEqual(client.get("/ready").status_code, 200)
                response = client.get("/api/imports/job-1")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["status"], "partial")
                self.assertEqual(
                    response.json()["pageQualitySummary"]["statusCounts"]["low_quality"], 1
                )
            finally:
                sys.modules.pop("src.api", None)


if __name__ == "__main__":
    unittest.main()
