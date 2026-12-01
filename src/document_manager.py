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
        completed_pages = set(job.get("completedPages", []))
        failed_pages = {item.get("page") for item in job.get("failedPages", [])}
        intercepted_pages = {
            item.get("page") for item in job.get("interceptedPages", [])
        }
        completed = len(completed_pages)
        failed = len(failed_pages)
        intercepted = len(intercepted_pages)
        processed = len(completed_pages | failed_pages | intercepted_pages)
        return {
            "processedPages": processed,
            "completedPages": completed,
            "interceptedPages": intercepted,
            "failedPages": failed,
            "totalPages": total,
            "percent": round(processed * 100 / total, 2) if total else 0.0,
        }

    @staticmethod
    def _quality_summary(job: Dict[str, Any]) -> Dict[str, Any]:
        counts = {
            "success": 0,
            "blank": 0,
            "ocr_empty_nonblank": 0,
            "low_quality": 0,
            "failed": 0,
        }
        for item in job.get("pageQuality", {}).values():
            status = item.get("status")
            if status in counts:
                counts[status] += 1
        return {
            "statusCounts": counts,
            "acceptedPageCount": len(set(job.get("completedPages", []))),
            "interceptedPageCount": len({
                item.get("page") for item in job.get("interceptedPages", [])
            }),
            "failedPageCount": len({
                item.get("page") for item in job.get("failedPages", [])
            }),
        }

    def _persist_job(self, job: Dict[str, Any]) -> None:
        job["progress"] = self._progress(job)
        job["pageQualitySummary"] = self._quality_summary(job)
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
            "interceptedPages": [],
            "failedPages": [],
            "pageQuality": {},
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
        if job.get("status") not in {"failed", "partial", "cancelled"}:
            return job
        job["status"] = "queued"
        job["retryCount"] = int(job.get("retryCount", 0)) + 1
        job["failureReason"] = None
        completed = set(job.get("completedPages", []))
        job["interceptedPages"] = []
        job["failedPages"] = []
        job["pageQuality"] = {
            page: item for page, item in job.get("pageQuality", {}).items()
            if item.get("page") in completed
        }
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
                    candidate_blocks = []
                    for page in batch_pages:
                        block = by_page.get(page)
                        if block is None or block.get("error") or block.get("ocrStatus") == "failed":
                            failed.append({
                                "page": page,
                                "status": "failed",
                                "source": (block or {}).get("source"),
                                "error": (block or {}).get("error", "missing or failed page result"),
                            })
                        else:
                            candidate_blocks.append(block)
                    gate_report: Dict[str, Any] = {}
                    chunks = []
                    if candidate_blocks:
                        chunks = build_page_aware_chunks(
                            candidate_blocks, file_name=job["fileName"], source=job["fileName"],
                            document_id=job["documentId"], document_hash=job["documentHash"],
                            gate_report=gate_report,
                        )
                    if chunks:
                        embeddings = self.embedder.embed_documents(
                            [chunk["content"] for chunk in chunks],
                            [chunk["metadata"]["chunkId"] for chunk in chunks],
                        )
                        self.store.upsert_chunks(chunks, embeddings)
                        batch_file = self.jobs_root / job_id / "batches" / f"batch-{batch_pages[0]:04d}.json"
                        batch_file.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
                        job["chunkCount"] = int(job.get("chunkCount", 0)) + len(chunks)
                    accepted_pages = set(gate_report.get("acceptedPages", []))
                    job["completedPages"] = sorted(
                        set(job.get("completedPages", [])) | accepted_pages
                    )
                    existing_intercepted = {
                        item["page"]: item for item in job.get("interceptedPages", [])
                    }
                    for item in gate_report.get("interceptedPages", []):
                        existing_intercepted[item["page"]] = item
                    job["interceptedPages"] = [
                        existing_intercepted[key] for key in sorted(existing_intercepted)
                    ]
                    existing_failed = {item["page"]: item for item in job.get("failedPages", [])}
                    for item in failed + gate_report.get("failedPages", []):
                        existing_failed[item["page"]] = item
                    job["failedPages"] = [existing_failed[key] for key in sorted(existing_failed)]
                    for block in blocks:
                        page = block.get("page")
                        if page is None:
                            continue
                        status = block.get("ocrStatus") if block.get("type") == "ocr" else "success"
                        if status not in {"success", "blank", "ocr_empty_nonblank", "low_quality", "failed"}:
                            status = "failed"
                        quality = block.get("ocrQuality") if isinstance(block.get("ocrQuality"), dict) else {}
                        job.setdefault("pageQuality", {})[str(page)] = {
                            "page": page,
                            "status": status,
                            "source": block.get("source"),
                            "reason": quality.get("reason") or block.get("error") or status,
                        }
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
            batch_files = sorted((self.jobs_root / job_id / "batches").glob("batch-*.json"))
            all_chunks = []
            for batch_file in batch_files:
                all_chunks.extend(json.loads(batch_file.read_text(encoding="utf-8")))
            if not all_chunks:
                job["status"] = "failed"
                job["failureReason"] = "没有页面通过质量门禁，未创建可检索文档"
                self._persist_job(job)
                return
            (self.root / f"{job['documentId']}.chunks.json").write_text(
                json.dumps(all_chunks, ensure_ascii=False, indent=2), encoding="utf-8")
            has_actionable_intercepts = any(
                item.get("status") in {"ocr_empty_nonblank", "low_quality"}
                for item in job.get("interceptedPages", [])
            )
            final_status = (
                "partial" if job.get("failedPages") or has_actionable_intercepts else "ready"
            )
            record = {
                "documentId": job["documentId"], "fileName": job["fileName"],
                "documentHash": job["documentHash"], "fileType": "pdf",
                "pages": all_pages, "totalPages": len(all_pages),
                "chunkCount": len(all_chunks), "status": final_status,
                "pageQualitySummary": self._quality_summary(job),
                "interceptedPages": job.get("interceptedPages", []),
                "failedPages": job.get("failedPages", []),
            }
            self.registry[job["documentId"]] = record
            self._save_registry()
            job["status"] = final_status
            job["chunkCount"] = len(all_chunks)
            job["failureReason"] = (
                "部分页面被质量门禁拦截；已成功页面保持可检索"
                if final_status == "partial" else None
            )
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
        gate_report: Dict[str, Any] = {}
        chunks = ingest_pdf_v2(path, file_name=name, page_numbers=pages,
                               source=name, document_id=document_id,
                               document_hash=digest, gate_report=gate_report)
        if not chunks:
            raise ValueError(
                "所选页面均未通过 OCR 质量门禁，未写入向量数据库"
            )
        embeddings = self.embedder.embed_documents(
            [chunk["content"] for chunk in chunks],
            [chunk["metadata"]["chunkId"] for chunk in chunks],
        )
        self.store.upsert_chunks(chunks, embeddings)
        partial = bool(gate_report.get("failedPages")) or any(
            item.get("status") in {"ocr_empty_nonblank", "low_quality"}
            for item in gate_report.get("interceptedPages", [])
        )
        record = {
            "documentId": document_id,
            "fileName": name,
            "documentHash": digest,
            "pages": pages,
            "chunkCount": len(chunks),
            "status": "partial" if partial else "ready",
            "pageQualitySummary": gate_report,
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
