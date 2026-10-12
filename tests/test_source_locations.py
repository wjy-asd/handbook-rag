import tempfile
import unittest
from pathlib import Path

from src.multiformat_ingestion import ingest_text_format


class SourceLocationTests(unittest.TestCase):
    def test_invalid_docx_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "broken.docx"
            path.write_bytes(b"not a zip")
            with self.assertRaisesRegex(ValueError, "有效的 Office Open XML"):
                ingest_text_format(path, path.name, path.name, "d", "h")


if __name__ == "__main__":
    unittest.main()
