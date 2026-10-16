"""Safe, isolated document registry and V2 index manager.

The manager deliberately owns only a new V2 directory.  It never reads from
or writes to the legacy production collection.
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import uuid
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.document_ingestion import document_id_for, sha256_file
from src.embedding import OllamaEmbedding
from src.pipeline import ingest_pdf_v2
from src.multiformat_ingestion import ingest_text_format
from src.document_ingestion import build_page_aware_chunks
from src.parser import smart_parse_pdf_pages
from src.retriever_router import V2VectorRetriever
from src.retriever_router import RetrieverRouter
from src.reranker import SentenceTransformersReranker, RerankerError
from src.retrieval import BM25Retriever, HybridRetriever
from src.vector_store_v2 import ChromaV2Store


class DocumentManager:
    def __init__(self, root: str = "artifacts/service_v2", store=None, embedder=None,
                 max_pages: int = 3, resume_jobs: bool = True):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.registry_path = self.root / "documents.json"
        self.jobs_path = self.root / "import_jobs.json"
        self.jobs_root = self.root / "import_jobs"
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self.store = store or ChromaV2Store(str(self.root / "vector_db"), "student_handbook_service_v2")
        self.embedder = embedder or OllamaEmbedding()
        self.max_pages = max(1, int(max_pages))
        self.registry = self._load_registry()
        self.jobs = self._load_jobs()
        self._job_lock = threading.RLock()
        self._workers: Dict[str, threading.Thread] = {}
        self.job_batch_size = max(1, int(os.getenv("RAG_IMPORT_BATCH_PAGES", "10")))
        if resume_jobs:
            self._resume_jobs()

    def _load_registry(self) -> Dict[str, Dict[str, Any]]:
        if not self.registry_path.exists():
            return {}
        return json.loads(self.registry_path.read_text(encoding="utf-8"))

    def _save_registry(self) -> None:
        temporary = self.registry_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.registry, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.registry_path)

    def _load_jobs(self) -> Dict[str, Dict[str, Any]]:
        if not self.jobs_path.exists():
            return {}
        try:
            value = json.loads(self.jobs_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return value if isinstance(value, dict) else {}

    def _save_jobs(self) -> None:
        temporary = self.jobs_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.jobs, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.jobs_path)

    @staticmethod
    def _progress(job: Dict[str, Any]) -> Dict[str, Any]:
        total = int(job.get("totalPages", 0))
        completed = len(set(job.get("completedPages", [])))
        failed = len(set(item.get("page") for item in job.get("failedPages", [])))
        processed = completed + failed
        return {
            "processedPages": processed,
            "completedPages": completed,
            "failedPages": failed,
            "totalPages": total,
            "percent": round(processed * 100 / total, 2) if total else 0.0,
        }

    def _persist_job(self, job: Dict[str, Any]) -> None:
        job["progress"] = self._progress(job)
        with self._job_lock:
            self.jobs[job["jobId"]] = job
            self._save_jobs()

    def _resume_jobs(self) -> None:
        for job in list(self.jobs.values()):
            if job.get("status") in {"queued", "processing"}:
                job["status"] = "queued"
                job["resumeCount"] = int(job.get("resumeCount", 0)) + 1
                self._persist_job(job)
                self._start_job(job["jobId"])

    def list_imports(self) -> List[Dict[str, Any]]:
        with self._job_lock:
            return [dict(item) for item in self.jobs.values()]

    def get_import(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._job_lock:
            job = self.jobs.get(job_id)
            return dict(job) if job else None

    def create_pdf_upload_path(self, file_name: str) -> Path:
        suffix = Path(file_name).suffix.lower()
        if suffix != ".pdf":
            raise ValueError("上传路径只用于 PDF")
        upload_root = self.root / ".uploads"
        upload_root.mkdir(parents=True, exist_ok=True)
        return upload_root / f"{uuid.uuid4().hex}.pdf"

    def create_pdf_import(self, path: str | Path, file_name: Optional[str] = None) -> Dict[str, Any]:
        """Create a persistent all-pages PDF job and start/resume its worker."""
        source = Path(path).resolve()
        if source.suffix.lower() != ".pdf" or not source.is_file():
            raise ValueError("仅支持存在的 PDF 文件")
        name = Path(file_name or source.name).name
        digest = sha256_file(source)
        for record in self.registry.values():
            if record.get("documentHash") == digest:
                return {**record, "duplicate": True}
        for job in self.jobs.values():
            if job.get("documentHash") == digest and job.get("status") not in {"failed", "cancelled"}:
                return {**job, "duplicate": True}
        import_id = uuid.uuid4().hex
        document_id = document_id_for(name, digest)
        job_dir = self.jobs_root / import_id
        batches_dir = job_dir / "batches"
        batches_dir.mkdir(parents=True, exist_ok=True)
        stored_source = job_dir / "source.pdf"
        # Copy uploaded data into the job-owned directory. Never move or alter
        # a caller-owned source such as the protected handbook PDF.
        shutil.copy2(source, stored_source)
        import pdfplumber
        with pdfplumber.open(stored_source) as pdf:
            total_pages = len(pdf.pages)
        job = {
            "jobId": import_id,
            "documentId": document_id,
            "fileName": name,
            "documentHash": digest,
            "fileType": "pdf",
            "sourcePath": str(stored_source),
            "status": "queued",
            "totalPages": total_pages,
            "completedPages": [],
            "failedPages": [],
            "chunkCount": 0,
            "batchSize": self.job_batch_size,
            "resumeCount": 0,
            "retryCount": 0,
            "createdAt": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
            "updatedAt": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        }
        self._persist_job(job)
        self._start_job(import_id)
        return {**job, "progress": self._progress(job), "duplicate": False}

    def _start_job(self, job_id: str) -> None:
        with self._job_lock:
            current = self._workers.get(job_id)
            if current and current.is_alive():
                return
            worker = threading.Thread(target=self._run_job, args=(job_id,), daemon=True,
                                      name=f"pdf-import-{job_id[:8]}")
            self._workers[job_id] = worker
            worker.start()

    def retry_import(self, job_id: str) -> Optional[Dict[str, Any]]:
        job = self.get_import(job_id)
        if job is None:
            return None
        if job.get("status") not in {"failed", "cancelled"}:
            return job
        job["status"] = "queued"
        job["retryCount"] = int(job.get("retryCount", 0)) + 1
        job["failureReason"] = None
        self._persist_job(job)
        self._start_job(job_id)
        return job

    def _run_job(self, job_id: str) -> None:
        job = self.get_import(job_id)
        if job is None:
            return
        try:
            job["status"] = "processing"
            job["updatedAt"] = __import__("datetime").datetime.now().isoformat(timespec="seconds")
            self._persist_job(job)
            all_pages = list(range(1, int(job["totalPages"]) + 1))
            completed = set(job.get("completedPages", []))
            pending = [page for page in all_pages if page not in completed]
            source = Path(job["sourcePath"])
            for offset in range(0, len(pending), int(job.get("batchSize", self.job_batch_size))):
                batch_pages = pending[offset:offset + int(job.get("batchSize", self.job_batch_size))]
                try:
                    blocks = smart_parse_pdf_pages(str(source), batch_pages)
                    by_page = {int(block.get("page")): block for block in blocks}
                    failed = []
                    good_blocks = []
                    for page in batch_pages:
                        block = by_page.get(page)
                        if block is None or block.get("error"):
                            failed.append({"page": page, "error": (block or {}).get("error", "missing or failed page result")})
                        else:
                            good_blocks.append(block)
                    if good_blocks:
                        chunks = build_page_aware_chunks(
                            good_blocks, file_name=job["fileName"], source=job["fileName"],
                            document_id=job["documentId"], document_hash=job["documentHash"],
                        )
                        embeddings = self.embedder.embed_documents(
                            [chunk["content"] for chunk in chunks],
                            [chunk["metadata"]["chunkId"] for chunk in chunks],
                        )
                        self.store.upsert_chunks(chunks, embeddings)
                        batch_file = self.jobs_root / job_id / "batches" / f"batch-{batch_pages[0]:04d}.json"
                        batch_file.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
                        job["chunkCount"] = int(job.get("chunkCount", 0)) + len(chunks)
                    job["completedPages"] = sorted(set(job.get("completedPages", [])) | {b.get("page") for b in good_blocks})
                    existing_failed = {item["page"]: item for item in job.get("failedPages", [])}
                    for item in failed:
                        existing_failed[item["page"]] = item
                    job["failedPages"] = [existing_failed[key] for key in sorted(existing_failed)]
                    job["updatedAt"] = __import__("datetime").datetime.now().isoformat(timespec="seconds")
                    self._persist_job(job)
                except Exception as exc:
                    job["status"] = "failed"
                    job["failureReason"] = (
                        f"batch pages {batch_pages}: {type(exc).__name__}: {exc}\n"
                        f"{traceback.format_exc(limit=6)}"
                    )
                    job["updatedAt"] = __import__("datetime").datetime.now().isoformat(timespec="seconds")
                    self._persist_job(job)
                    return
            if job.get("failedPages"):
                job["status"] = "failed"
                job["failureReason"] = "部分页面处理失败，未标记为 Ready"
                self._persist_job(job)
                return
            batch_files = sorted((self.jobs_root / job_id / "batches").glob("batch-*.json"))
            all_chunks = []
            for batch_file in batch_files:
                all_chunks.extend(json.loads(batch_file.read_text(encoding="utf-8")))
            (self.root / f"{job['documentId']}.chunks.json").write_text(
                json.dumps(all_chunks, ensure_ascii=False, indent=2), encoding="utf-8")
            record = {
                "documentId": job["documentId"], "fileName": job["fileName"],
                "documentHash": job["documentHash"], "fileType": "pdf",
                "pages": all_pages, "totalPages": len(all_pages),
                "chunkCount": len(all_chunks), "status": "ready",
            }
            self.registry[job["documentId"]] = record
            self._save_registry()
            job["status"] = "ready"
            job["chunkCount"] = len(all_chunks)
            job["failureReason"] = None
            self._persist_job(job)
        except Exception as exc:
            job["status"] = "failed"
            job["failureReason"] = str(exc)
            self._persist_job(job)
        finally:
            with self._job_lock:
                self._workers.pop(job_id, None)

    def list_documents(self) -> List[Dict[str, Any]]:
        return list(self.registry.values())

    def index_pdf(self, pdf_path: str | Path, file_name: Optional[str] = None,
                  page_numbers: Optional[List[int]] = None) -> Dict[str, Any]:
        path = Path(pdf_path).resolve()
        if path.suffix.lower() != ".pdf":
            raise ValueError("仅支持 PDF 文件")
        if not path.is_file():
            raise FileNotFoundError(str(path))
        pages = sorted(set(page_numbers or []))
        if not pages or len(pages) > self.max_pages:
            raise ValueError(f"必须显式指定 1-{self.max_pages} 个物理页码")
        name = Path(file_name or path.name).name
        digest = sha256_file(path)
        for record in self.registry.values():
            if record["documentHash"] == digest:
                return {**record, "duplicate": True}
        document_id = document_id_for(name, digest)
        chunks = ingest_pdf_v2(path, file_name=name, page_numbers=pages,
                               source=name, document_id=document_id,
                               document_hash=digest)
        embeddings = self.embedder.embed_documents(
            [chunk["content"] for chunk in chunks],
            [chunk["metadata"]["chunkId"] for chunk in chunks],
        )
        self.store.upsert_chunks(chunks, embeddings)
        record = {
            "documentId": document_id,
            "fileName": name,
            "documentHash": digest,
            "pages": pages,
            "chunkCount": len(chunks),
            "status": "ready",
        }
        self.registry[document_id] = record
        self._save_registry()
        (self.root / f"{document_id}.chunks.json").write_text(
            json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return {**record, "duplicate": False}

    def index_document(self, path: str | Path, file_name: Optional[str] = None,
                       page_numbers: Optional[List[int]] = None) -> Dict[str, Any]:
        """Index PDF or structure-aware DOCX/TXT/Markdown in the same V2 store."""
        path = Path(path).resolve()
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return self.index_pdf(path, file_name, page_numbers)
        if suffix not in {".docx", ".txt", ".md", ".markdown"}:
            raise ValueError("仅支持 PDF、DOCX、TXT 和 Markdown")
        if not path.is_file():
            raise FileNotFoundError(str(path))
        name = Path(file_name or path.name).name
        digest = sha256_file(path)
        for record in self.registry.values():
            if record["documentHash"] == digest:
                return {**record, "duplicate": True}
        document_id = document_id_for(name, digest)
        chunks = ingest_text_format(path, name, name, document_id, digest)
        if not chunks:
            raise ValueError("文档没有可索引内容")
        embeddings = self.embedder.embed_documents(
            [chunk["content"] for chunk in chunks],
            [chunk["metadata"]["chunkId"] for chunk in chunks],
        )
        self.store.upsert_chunks(chunks, embeddings)
        record = {"documentId": document_id, "fileName": name, "documentHash": digest,
                  "fileType": suffix.lstrip("."), "chunkCount": len(chunks), "status": "ready"}
        self.registry[document_id] = record
        self._save_registry()
        (self.root / f"{document_id}.chunks.json").write_text(
            json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
        return {**record, "duplicate": False}

    def delete_document(self, document_id: str) -> bool:
        record = self.registry.pop(document_id, None)
        if record is None:
            return False
        self.store.delete_document(document_id)
        chunk_file = self.root / f"{document_id}.chunks.json"
        if chunk_file.exists():
            chunk_file.unlink()
        self._save_registry()
        return True

    def vector_retriever(self):
        return V2VectorRetriever(self.store, self.embedder)

    def retriever(self, mode: str = "vector_only", document_ids: Optional[List[str]] = None):
        available = set(self.registry)
        selected = available if document_ids is None else set(document_ids)
        unknown = selected - available
        if unknown:
            raise ValueError(f"未知文档: {sorted(unknown)}")
        if not selected:
            raise ValueError("至少选择一个已 Ready 文档")
        vector = self.vector_retriever()
        chunks = []
        for record in self.registry.values():
            if record["documentId"] not in selected:
                continue
            chunk_file = self.root / f"{record['documentId']}.chunks.json"
            if chunk_file.exists():
                chunks.extend(json.loads(chunk_file.read_text(encoding="utf-8")))
        bm25 = BM25Retriever(chunks)
        hybrid = HybridRetriever(bm25, lambda query, top_k: vector.retrieve(query, top_k, selected))
        reranker = None
        candidate_k = int(os.getenv("RAG_RERANKER_CANDIDATE_K", "12"))
        if mode in {"hybrid_reranker", "hybrid_rerank"}:
            model_name = os.getenv("RAG_RERANKER_MODEL", "").strip()
            if not model_name:
                raise RerankerError(
                    "hybrid_reranker 已显式启用，但未设置 RAG_RERANKER_MODEL；未回退到 Hybrid"
                )
            reranker = SentenceTransformersReranker(
                model_name,
                device=os.getenv("RAG_RERANKER_DEVICE") or None,
                max_length=int(os.getenv("RAG_RERANKER_MAX_LENGTH", "512")),
                local_files_only=os.getenv("RAG_RERANKER_LOCAL_FILES_ONLY", "0").lower()
                in {"1", "true", "yes", "on"},
            )
        return RetrieverRouter(
            lambda query, top_k: vector.retrieve(query, top_k, selected),
            hybrid.retrieve,
            reranker=reranker,
            mode=mode,
            candidate_k=candidate_k,
        )
