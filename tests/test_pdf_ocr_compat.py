import math
import unittest
from unittest.mock import patch

import numpy as np

from src.parser import pdf_ocr


BOX_1 = [[0, 0], [20, 0], [20, 10], [0, 10]]
BOX_2 = [[0, 20], [30, 20], [30, 30], [0, 30]]


class RecordingPaddleOCR:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeV2Engine:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def ocr(self, image, cls=False):
        self.calls.append((image, cls))
        if self.error:
            raise self.error
        return self.result


class FakeV3Engine:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def predict(self, image, **kwargs):
        self.calls.append((image, kwargs))
        if self.error:
            raise self.error
        return self.result


class JsonOCRResult:
    def __init__(self, payload):
        self.json = {"res": payload}


class FakeImage:
    def __init__(self, page):
        self.page = page


class PaddleOCRCompatibilityTests(unittest.TestCase):
    def tearDown(self):
        pdf_ocr.ocr_engine = None
        if hasattr(pdf_ocr, "ocr_engine_major_version"):
            pdf_ocr.ocr_engine_major_version = None

    def test_installed_major_version_is_read_from_package_metadata(self):
        with patch.object(pdf_ocr, "package_version", return_value="3.7.0"):
            self.assertEqual(pdf_ocr._paddleocr_major_version(), 3)

    def test_engine_remains_lazy_until_ocr_is_requested(self):
        self.assertIsNone(pdf_ocr.ocr_engine)

    def test_v2_initialization_uses_v2_parameters_only(self):
        engine = pdf_ocr._create_ocr_engine(
            major_version=2, paddleocr_cls=RecordingPaddleOCR
        )
        self.assertEqual(engine.kwargs, {
            "use_angle_cls": True,
            "lang": "ch",
            "use_gpu": False,
            "show_log": False,
        })

    def test_v3_initialization_uses_supported_v3_parameters_only(self):
        engine = pdf_ocr._create_ocr_engine(
            major_version=3, paddleocr_cls=RecordingPaddleOCR
        )
        self.assertEqual(engine.kwargs, {
            "lang": "ch",
            "device": "cpu",
            "enable_mkldnn": False,
            "use_textline_orientation": True,
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
        })
        self.assertNotIn("use_gpu", engine.kwargs)
        self.assertNotIn("use_logger", engine.kwargs)
        self.assertNotIn("use_angle_cls", engine.kwargs)

    def test_v3_initialization_accepts_explicit_local_model_directories(self):
        engine = pdf_ocr._create_ocr_engine(
            major_version=3,
            paddleocr_cls=RecordingPaddleOCR,
            model_dirs={
                "text_detection_model_dir": "det",
                "text_recognition_model_dir": "rec",
                "textline_orientation_model_dir": "cls",
            },
        )
        self.assertNotIn("lang", engine.kwargs)
        self.assertEqual(engine.kwargs["text_detection_model_dir"], "det")
        self.assertEqual(engine.kwargs["text_recognition_model_dir"], "rec")
        self.assertEqual(engine.kwargs["textline_orientation_model_dir"], "cls")

    def test_v2_call_uses_ocr_with_cls(self):
        engine = FakeV2Engine(result=[[[BOX_1, ("正文", 0.9)]]])
        records = pdf_ocr.recognize_image("image", engine=engine, major_version=2)
        self.assertEqual(engine.calls, [("image", True)])
        self.assertEqual(records[0]["text"], "正文")

    def test_v3_call_uses_predict_with_supported_flags(self):
        engine = FakeV3Engine(result=[{
            "rec_texts": ["正文"],
            "rec_scores": [0.9],
            "rec_polys": [BOX_1],
            "rec_boxes": [[0, 0, 20, 10]],
        }])
        records = pdf_ocr.recognize_image("image", engine=engine, major_version=3)
        self.assertEqual(engine.calls, [("image", {
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": True,
        })])
        self.assertEqual(records[0]["text"], "正文")

    def test_v2_nested_result_preserves_multiple_lines_and_order(self):
        raw = [[
            [BOX_1, ("第一行", 0.91)],
            [BOX_2, ("第二行", 0.82)],
        ]]
        records = pdf_ocr._normalize_ocr_records(raw, major_version=2)
        self.assertEqual([item["text"] for item in records], ["第一行", "第二行"])
        self.assertEqual([item["score"] for item in records], [0.91, 0.82])
        self.assertEqual(records[0]["box"], BOX_1)
        self.assertEqual(records[1]["order"], 1)

    def test_v3_ocr_result_preserves_text_score_polygon_and_box(self):
        raw = [{
            "rec_texts": ["第一行", "第二行"],
            "rec_scores": np.array([0.93, 0.84]),
            "rec_polys": np.array([BOX_1, BOX_2]),
            "rec_boxes": np.array([[0, 0, 20, 10], [0, 20, 30, 30]]),
        }]
        records = pdf_ocr._normalize_ocr_records(raw, major_version=3)
        self.assertEqual([item["text"] for item in records], ["第一行", "第二行"])
        self.assertEqual(records[0]["polygon"], BOX_1)
        self.assertEqual(records[0]["boundingBox"], [0, 0, 20, 10])
        self.assertEqual(records[0]["box"], BOX_1)

    def test_v3_json_result_and_rec_boxes_fallback_are_supported(self):
        raw = [JsonOCRResult({
            "rec_texts": ["单行"],
            "rec_scores": [0.77],
            "rec_boxes": [[1, 2, 30, 40]],
        })]
        records = pdf_ocr._normalize_ocr_records(raw, major_version=3)
        self.assertEqual(records[0]["text"], "单行")
        self.assertIsNone(records[0]["polygon"])
        self.assertEqual(records[0]["box"], [1, 2, 30, 40])

    def test_empty_results_are_valid_and_return_no_records(self):
        cases = [
            (None, 2),
            ([], 2),
            ([None], 2),
            ([], 3),
            ([{"rec_texts": [], "rec_scores": [], "rec_polys": [], "rec_boxes": []}], 3),
        ]
        for raw, major in cases:
            with self.subTest(raw=raw, major=major):
                self.assertEqual(pdf_ocr._normalize_ocr_records(raw, major), [])

    def test_v3_missing_required_field_is_explicit_error(self):
        with self.assertRaisesRegex(pdf_ocr.OCRCompatibilityError, "rec_texts"):
            pdf_ocr._normalize_ocr_records([{
                "rec_scores": [0.9], "rec_polys": [BOX_1]
            }], major_version=3)

    def test_v3_coordinate_count_mismatch_is_explicit_error(self):
        with self.assertRaisesRegex(pdf_ocr.OCRCompatibilityError, "rec_polys"):
            pdf_ocr._normalize_ocr_records([{
                "rec_texts": ["一", "二"],
                "rec_scores": [0.9, 0.8],
                "rec_polys": [BOX_1],
                "rec_boxes": [[0, 0, 20, 10], [0, 20, 30, 30]],
            }], major_version=3)

    def test_v3_confidence_count_mismatch_is_explicit_error(self):
        with self.assertRaisesRegex(pdf_ocr.OCRCompatibilityError, "rec_scores"):
            pdf_ocr._normalize_ocr_records([{
                "rec_texts": ["一", "二"],
                "rec_scores": [0.9],
                "rec_polys": [BOX_1, BOX_2],
            }], major_version=3)

    def test_invalid_confidence_is_never_silently_accepted(self):
        for value in ("bad", math.nan, math.inf, -0.1, 1.1, True):
            raw = [{
                "rec_texts": ["正文"],
                "rec_scores": [value],
                "rec_polys": [BOX_1],
            }]
            with self.subTest(value=value):
                with self.assertRaisesRegex(pdf_ocr.OCRCompatibilityError, "confidence"):
                    pdf_ocr._normalize_ocr_records(raw, major_version=3)

    def test_unknown_result_structure_is_explicit_error(self):
        with self.assertRaisesRegex(pdf_ocr.OCRCompatibilityError, "unknown"):
            pdf_ocr._normalize_ocr_records([{"unexpected": []}], major_version=3)

    def test_engine_initialization_failure_is_wrapped_with_version(self):
        class BrokenPaddleOCR:
            def __init__(self, **kwargs):
                raise RuntimeError("init boom")

        with self.assertRaisesRegex(pdf_ocr.OCRCompatibilityError, "v3 initialization"):
            pdf_ocr._create_ocr_engine(
                major_version=3, paddleocr_cls=BrokenPaddleOCR
            )

    def test_inference_failure_is_not_converted_to_empty_records(self):
        engine = FakeV3Engine(error=RuntimeError("predict boom"))
        with self.assertRaisesRegex(pdf_ocr.OCRCompatibilityError, "v3 inference"):
            pdf_ocr.recognize_image("image", engine=engine, major_version=3)

    def test_pdf_page_flow_preserves_page_source_order_and_records(self):
        engine = FakeV3Engine(result=[{
            "rec_texts": ["第一行", "第二行"],
            "rec_scores": [0.95, 0.85],
            "rec_polys": [BOX_1, BOX_2],
            "rec_boxes": [[0, 0, 20, 10], [0, 20, 30, 30]],
        }])
        image = np.full((80, 120, 3), 255, dtype=np.uint8)
        image[20:30, 20:100] = 0
        with patch.object(pdf_ocr, "convert_from_path", return_value=[image]), \
                patch.object(pdf_ocr, "ocr_engine", engine), \
                patch.object(pdf_ocr, "ocr_engine_major_version", 3):
            blocks = pdf_ocr.ocr_pdf_spec_pages("sample.pdf", [10])

        self.assertEqual(blocks[0]["page"], 10)
        self.assertEqual(blocks[0]["source"], "sample.pdf")
        self.assertEqual(blocks[0]["content"], "第一行\n第二行")
        self.assertEqual([r["order"] for r in blocks[0]["ocr_records"]], [0, 1])
        self.assertEqual(blocks[0]["ocrStatus"], "success")
        self.assertTrue(all(r["page"] == 10 for r in blocks[0]["ocr_records"]))
        self.assertTrue(all(r["source"] == "sample.pdf" for r in blocks[0]["ocr_records"]))

    def test_page_flow_exposes_inference_error_in_block(self):
        engine = FakeV3Engine(error=RuntimeError("predict boom"))
        image = np.full((80, 120, 3), 255, dtype=np.uint8)
        image[20:30, 20:100] = 0
        with patch.object(pdf_ocr, "convert_from_path", return_value=[image]), \
                patch.object(pdf_ocr, "ocr_engine", engine), \
                patch.object(pdf_ocr, "ocr_engine_major_version", 3):
            blocks = pdf_ocr.ocr_pdf_spec_pages("sample.pdf", [1])

        self.assertEqual(blocks[0]["content"], "")
        self.assertEqual(blocks[0]["ocrStatus"], "failed")
        self.assertIn("v3 inference", blocks[0]["error"])
        self.assertEqual(blocks[0]["ocr_records"], [])


if __name__ == "__main__":
    unittest.main()
