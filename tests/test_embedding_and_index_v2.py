import tempfile
import unittest
from pathlib import Path

from src.embedding import EmbeddingError, OllamaEmbedding
from src.embedding_cache import EmbeddingCache
from src.vector_store_v2 import ChromaV2Store, V2IndexError


class FakeCollection:
    def __init__(self):
        self.upserts = []
        self.deletes = []

    def upsert(self, **kwargs):
        self.upserts.append(kwargs)

    def delete(self, **kwargs):
        self.deletes.append(kwargs)

    def query(self, **kwargs):
        return kwargs

    def count(self):
        return len(self.upserts[-1]["ids"]) if self.upserts else 0


class FakeClient:
    def __init__(self):
        self.collection = FakeCollection()

    def get_or_create_collection(self, name):
        return self.collection


class EmbeddingAndIndexTests(unittest.TestCase):
    def test_embedding_rejects_invalid_vector_instead_of_zero_fallback(self):
        embedder = OllamaEmbedding.__new__(OllamaEmbedding)
        embedder.expected_dimension = 2
        with self.assertRaises(EmbeddingError):
            embedder._validate_embedding([0.0, float("nan")], "chunk=c1")
        with self.assertRaises(EmbeddingError):
            embedder._validate_embedding([0.0], "chunk=c1")

    def test_document_embedding_error_includes_chunk_context(self):
        embedder = OllamaEmbedding.__new__(OllamaEmbedding)
        embedder.embed_query = lambda text, context="query": (_ for _ in ()).throw(
            EmbeddingError(context)
        )
        embedder.max_text_len = 1800
        embedder.sleep_sec = 0
        with self.assertRaisesRegex(EmbeddingError, "chunk=c42"):
            embedder.embed_documents(["内容"], ["c42"])

    def test_embedding_cache_is_versioned_by_model_and_dimension(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = EmbeddingCache(Path(directory) / "embedding.json")
            cache.set("文本", "bge-m3@v1", [0.1, 0.2], expected_dimension=2)
            self.assertEqual(cache.get("文本", "bge-m3@v1", 2), [0.1, 0.2])
            self.assertIsNone(cache.get("文本", "bge-m3@v2", 2))
            self.assertIsNone(cache.get("文本", "bge-m3@v1", 3))

    def test_v2_store_upserts_and_deletes_without_legacy_path(self):
        client = FakeClient()
        store = ChromaV2Store(
            persist_directory="artifacts/vector_db_v2_test",
            collection_name="student_handbook_v2_test",
            client=client,
        )
        chunk = {
            "id": "doc-1:chunk-1",
            "chunkId": "doc-1:chunk-1",
            "content": "内容",
            "metadata": {
                "documentId": "doc-1",
                "chunkId": "doc-1:chunk-1",
                "fileName": "handbook.pdf",
                "source": "handbook.pdf",
                "pageStart": 1,
                "pageEnd": 1,
            },
        }
        store.upsert_chunks([chunk], [[0.1, 0.2]])
        store.delete_document("doc-1")
        self.assertEqual(client.collection.upserts[0]["ids"], ["doc-1:chunk-1"])
        self.assertEqual(client.collection.deletes[0], {"where": {"documentId": "doc-1"}})

    def test_v2_store_rejects_legacy_path_and_incomplete_metadata(self):
        with self.assertRaises(V2IndexError):
            ChromaV2Store("artifacts/vector_db", client=FakeClient())
        store = ChromaV2Store("artifacts/vector_db_v2_test", client=FakeClient())
        with self.assertRaises(V2IndexError):
            store.upsert_chunks([{"id": "bad", "content": "x", "metadata": {}}], [[0.1]])


if __name__ == "__main__":
    unittest.main()
