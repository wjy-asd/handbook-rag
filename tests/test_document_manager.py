import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.document_manager import DocumentManager


class FakeStore:
    def __init__(self):
        self.upserts = []
        self.deleted = []

    def upsert_chunks(self, chunks, embeddings):
        self.upserts.append((chunks, embeddings))

    def delete_document(self, document_id):
        self.deleted.append(document_id)


class FakeEmbedder:
    def embed_documents(self, texts, chunk_ids=None):
        return [[1.0, 0.0] for _ in texts]


class FakePdf:
    pages = [object(), object()]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class DocumentManagerTests(unittest.TestCase):
    def test_duplicate_and_delete_are_hash_based(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "service"
            pdf = Path(directory) / "fixture.pdf"
            pdf.write_bytes(b"safe fixture")
            store = FakeStore()
            manager = DocumentManager(str(root), store=store, embedder=FakeEmbedder(), max_pages=3)
            chunks = [{
                "content": "内容",
                "metadata": {"documentId": "doc-1", "chunkId": "doc-1:c1"},
            }]
            with patch("src.document_manager.ingest_pdf_v2", return_value=chunks):
                first = manager.index_pdf(pdf, "fixture.pdf", [1])
                second = manager.index_pdf(pdf, "renamed.pdf", [1])
            self.assertFalse(first["duplicate"])
            self.assertTrue(second["duplicate"])
            self.assertEqual(len(store.upserts), 1)
            self.assertTrue(manager.delete_document(first["documentId"]))
            self.assertEqual(store.deleted, [first["documentId"]])

    def test_full_pdf_import_persists_progress_and_ready_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "service"
            pdf = Path(directory) / "full.pdf"
            pdf.write_bytes(b"full pdf fixture")
            store = FakeStore()
            manager = DocumentManager(
                str(root), store=store, embedder=FakeEmbedder(),
                max_pages=3, resume_jobs=False,
            )
            blocks = [
                {"page": 1, "content": "第一页的完整条款内容", "type": "text"},
                {"page": 2, "content": "第二页的完整条款内容", "type": "text"},
            ]
            with patch("pdfplumber.open", return_value=FakePdf()), \
                 patch("src.document_manager.smart_parse_pdf_pages", return_value=blocks):
                job = manager.create_pdf_import(pdf, "full.pdf")
                manager._workers[job["jobId"]].join(timeout=5)
            result = manager.get_import(job["jobId"])
            self.assertEqual(result["status"], "ready")
            self.assertEqual(result["progress"]["completedPages"], 2)
            self.assertEqual(result["progress"]["failedPages"], 0)
            self.assertEqual(len(store.upserts), 1)
            self.assertEqual(len(manager.list_documents()), 1)


if __name__ == "__main__":
    unittest.main()
