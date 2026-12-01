import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import runtime_config


class RuntimeConfigurationTests(unittest.TestCase):
    def _config(self, root: Path, content: str = "ocr: {}\n") -> Path:
        path = root / "config.yaml"
        path.write_text(content, encoding="utf-8")
        return path

    def test_environment_overrides_local_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self._config(root, "ocr:\n  device: gpu:0\n")
            with patch.dict("os.environ", {
                "RAG_CONFIG_FILE": str(config),
                "RAG_PADDLE_DEVICE": "cpu",
            }, clear=True):
                self.assertEqual(runtime_config.get_ocr_device(), "cpu")

    def test_paddle_model_root_resolves_all_three_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in (
                "PP-OCRv6_medium_det_infer",
                "PP-OCRv6_medium_rec_infer",
                "PP-LCNet_x1_0_textline_ori_infer",
            ):
                (root / name).mkdir()
            config = self._config(root)
            with patch.dict("os.environ", {
                "RAG_CONFIG_FILE": str(config),
                "RAG_PADDLE_MODEL_ROOT": str(root),
            }, clear=True):
                result = runtime_config.get_paddle_model_directories()
            self.assertEqual(len(result), 3)
            self.assertTrue(all(Path(value).is_dir() for value in result.values()))

    def test_incomplete_paddle_model_configuration_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "det"
            model.mkdir()
            config = self._config(root)
            with patch.dict("os.environ", {
                "RAG_CONFIG_FILE": str(config),
                "RAG_PADDLE_DET_MODEL_DIR": str(model),
            }, clear=True):
                with self.assertRaises(runtime_config.RuntimeConfigurationError):
                    runtime_config.get_paddle_model_directories()

    def test_configured_poppler_and_tesseract_paths_are_validated(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            poppler = root / "poppler"
            poppler.mkdir()
            (poppler / "pdftoppm.exe").write_bytes(b"")
            tesseract = root / "tesseract.exe"
            tesseract.write_bytes(b"")
            config = self._config(root)
            with patch.dict("os.environ", {
                "RAG_CONFIG_FILE": str(config),
                "RAG_POPPLER_PATH": str(poppler),
                "RAG_TESSERACT_CMD": str(tesseract),
            }, clear=True):
                self.assertEqual(runtime_config.get_poppler_path(), str(poppler))
                self.assertEqual(
                    runtime_config.get_tesseract_command(required=True),
                    str(tesseract),
                )

    def test_missing_explicit_tool_path_has_clear_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self._config(root)
            with patch.dict("os.environ", {
                "RAG_CONFIG_FILE": str(config),
                "RAG_POPPLER_PATH": str(root / "missing"),
            }, clear=True):
                with self.assertRaisesRegex(
                    runtime_config.RuntimeConfigurationError, "Poppler"
                ):
                    runtime_config.get_poppler_path()

    def test_project_ocr_entry_uses_runtime_model_and_device_configuration(self):
        from src.parser import pdf_ocr

        fake_engine = object()
        original_engine = pdf_ocr.ocr_engine
        original_major = pdf_ocr.ocr_engine_major_version
        pdf_ocr.ocr_engine = None
        pdf_ocr.ocr_engine_major_version = None
        model_dirs = {
            "text_detection_model_dir": "det",
            "text_recognition_model_dir": "rec",
            "textline_orientation_model_dir": "ori",
        }
        try:
            with patch.object(pdf_ocr, "_paddleocr_major_version", return_value=3), \
                    patch.object(pdf_ocr, "get_paddle_model_directories",
                                 return_value=model_dirs), \
                    patch.object(pdf_ocr, "get_ocr_device", return_value="gpu:0"), \
                    patch.object(pdf_ocr, "_create_ocr_engine",
                                 return_value=fake_engine) as create:
                self.assertIs(pdf_ocr._get_ocr_engine(), fake_engine)
            create.assert_called_once_with(
                major_version=3, model_dirs=model_dirs, device="gpu:0"
            )
        finally:
            pdf_ocr.ocr_engine = original_engine
            pdf_ocr.ocr_engine_major_version = original_major


if __name__ == "__main__":
    unittest.main()
