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


if __name__ == "__main__":
    unittest.main()
