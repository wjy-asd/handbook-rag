import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import src.agent_graph as agent_graph
from src.citation import classify_evidence_role
from src.document_ingestion import build_page_aware_chunks
from src.retriever_router import V2VectorRetriever
from src.vector_store_v2 import ChromaV2Store


class FakeSmokeEmbedder:
    def embed_documents(self, texts, chunk_ids=None):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, query):
        return [1.0, 0.0]


class FakeSmokeLLM:
    def __init__(self):
        self.calls = []

    def invoke(self, prompt):
        self.calls.append(prompt)
        if len(self.calls) == 1:
            return SimpleNamespace(content='{"need_retrieval": true, "rewrite_query": "奖学金"}')
        if len(self.calls) == 2:
            return SimpleNamespace(content='{"enough": true, "new_query": ""}')
        return SimpleNamespace(content="依据规定，满足条件。[chunkId=smoke-doc:parent:placeholder]")


class V2FakeE2ETests(unittest.TestCase):
    def test_page_chunks_to_chroma_router_graph_and_citation(self):
        blocks = [{
            "page": 1,
            "content": "第一章 奖学金\n第一条 申请条件\n申请人应完成规定课程并提交材料。",
            "type": "text",
        }]
        chunks = build_page_aware_chunks(
            blocks, file_name="fixture.pdf", document_id="smoke-doc", document_hash="hash"
        )
        # Use the generated stable ID in the fake answer rather than inventing
        # a second fixture format.
        factual_chunks = [
            item for item in chunks if classify_evidence_role(item) == "content"
        ]
        self.assertEqual(len(factual_chunks), 1)
        chunk_id = factual_chunks[0]["metadata"]["chunkId"]

        class SmokeLLM(FakeSmokeLLM):
            def invoke(self, prompt):
                response = super().invoke(prompt)
                if len(self.calls) == 3:
                    response.content = f"依据规定，满足条件。[chunkId={chunk_id}]"
                return response

        store = None
        old = (agent_graph.llm, agent_graph.retriever_backend)
        try:
            with tempfile.TemporaryDirectory() as directory:
                store = ChromaV2Store(str(Path(directory) / "v2"), "smoke")
                try:
                    embedder = FakeSmokeEmbedder()
                    store.upsert_chunks(chunks, embedder.embed_documents([item["content"] for item in chunks]))
                    agent_graph.configure_retriever(V2VectorRetriever(store, embedder))
                    agent_graph.llm = SmokeLLM()
                    answer, _ = agent_graph.run_agent("奖学金申请条件是什么？", max_retrieval_attempts=1)
                    self.assertIn(f"[chunkId={chunk_id}]", answer)
                    self.assertEqual(store.count(), len(chunks))
                finally:
                    if hasattr(store.client, "_system"):
                        try:
                            store.client._system.stop()
                        except (AttributeError, RuntimeError):
                            pass
        finally:
            agent_graph.llm, agent_graph.retriever_backend = old


if __name__ == "__main__":
    unittest.main()
