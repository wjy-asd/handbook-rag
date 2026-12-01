import unittest

from src.parser import pdf_ocr


class RecordingPaddleOCR:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class PaddleOCRMkldnnConfigurationTests(unittest.TestCase):
    def test_v3_gpu_path_does_not_receive_cpu_mkldnn_override(self):
        engine = pdf_ocr._create_ocr_engine(
            major_version=3,
            paddleocr_cls=RecordingPaddleOCR,
            device="gpu:0",
        )

        self.assertEqual(engine.kwargs["device"], "gpu:0")
        self.assertNotIn("enable_mkldnn", engine.kwargs)


if __name__ == "__main__":
    unittest.main()
