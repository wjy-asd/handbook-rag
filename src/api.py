"""Optional FastAPI HTTP adapter for the shared RAG components.

FastAPI is intentionally imported lazily so the core library remains usable in
the existing OCR/Chroma environment when the web extra is not installed.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from src.agent_graph import run_agent_state, configure_retriever
from src.document_manager import DocumentManager
from pydantic import BaseModel, Field

try:
    from fastapi import FastAPI, File, Header, HTTPException, UploadFile
    from fastapi.responses import JSONResponse
    FASTAPI_AVAILABLE = True
except ImportError:
    FastAPI = File = Header = HTTPException = UploadFile = JSONResponse = None
    FASTAPI_AVAILABLE = False


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    chat_history: List[Dict[str, Any]] = Field(default_factory=list)
    max_retrieval_attempts: int = Field(default=2, ge=1, le=5)
    strategy: str = Field(default="vector_only")


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)
    strategy: str = Field(default="vector_only")


def create_app(manager: Optional[DocumentManager] = None):
    if not FASTAPI_AVAILABLE:
        raise RuntimeError("FastAPI extra 未安装，请安装 requirements 的 web 依赖")

    service = manager or DocumentManager(
        root=os.getenv("RAG_SERVICE_ROOT", "artifacts/service_v2"),
        max_pages=int(os.getenv("RAG_MAX_PAGES_PER_UPLOAD", "3")),
    )
    app = FastAPI(title="Student Handbook RAG", version="0.1.0")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        try:
            return {"status": "ready", "documents": len(service.list_documents())}
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    @app.post("/api/chat")
    def chat(request: ChatRequest, x_request_id: Optional[str] = Header(default=None)):
        try:
            configure_retriever(service.retriever(request.strategy))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        state = run_agent_state(request.query, request.chat_history, request.max_retrieval_attempts)
        return {
            "requestId": x_request_id or str(uuid4()),
            "answer": state["final_answer"],
            "structuredAnswer": {
                "answer": state["final_answer"],
                "status": state.get("answer_status") or state.get("answer_citation_status"),
                "citationChunkIds": state.get("answer_citation_ids") or [],
                "candidateSources": state.get("citations") or [],
                "failureReason": state.get("failure_reason"),
            },
            "chatHistory": state["chat_history"],
            "citations": state.get("citations", []),
            "citationStatus": state.get("citation_status"),
            "answerCitationStatus": state.get("answer_citation_status"),
            "failureReason": state.get("failure_reason"),
        }

    @app.post("/api/retrieve")
    def retrieve(request: RetrieveRequest):
        try:
            backend = service.retriever(request.strategy)
            return {"results": backend.retrieve(request.query, request.top_k), "strategy": request.strategy}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/documents")
    def documents():
        return {"documents": service.list_documents()}

    @app.get("/api/imports")
    def imports():
        return {"imports": service.list_imports()}

    @app.get("/api/imports/{job_id}")
    def import_status(job_id: str):
        job = service.get_import(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="import job not found")
        return job

    @app.post("/api/imports/{job_id}/retry")
    def retry_import(job_id: str):
        job = service.retry_import(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="import job not found")
        return job

    @app.delete("/api/documents/{document_id}")
    def delete_document(document_id: str):
        if not service.delete_document(document_id):
            raise HTTPException(status_code=404, detail="document not found")
        return {"deleted": True, "documentId": document_id}

    @app.post("/api/documents")
    async def upload_document(file: UploadFile = File(...), pages: str = ""):
        allowed = {".pdf", ".docx", ".txt", ".md", ".markdown"}
        suffix = Path(file.filename or "").suffix.lower()
        if not file.filename or suffix not in allowed:
            raise HTTPException(status_code=400, detail="仅支持 PDF、DOCX、TXT 和 Markdown 文件")
        try:
            requested_pages = [int(item) for item in pages.split(",") if item.strip()]
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="pages 必须是逗号分隔的整数") from exc
        temp_path = None
        max_bytes = int(os.getenv("RAG_MAX_UPLOAD_BYTES", "0"))
        total_bytes = 0
        try:
            if suffix == ".pdf" and not requested_pages:
                temp_path = service.create_pdf_upload_path(file.filename)
                handle = temp_path.open("wb")
            else:
                handle = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
                temp_path = Path(handle.name)
            with handle:
                while chunk := await file.read(1024 * 1024):
                    total_bytes += len(chunk)
                    if max_bytes > 0 and total_bytes > max_bytes:
                        raise ValueError(f"文件超过大小限制: {max_bytes} bytes")
                    handle.write(chunk)
            if suffix == ".pdf" and not requested_pages:
                return JSONResponse(
                    status_code=202,
                    content=service.create_pdf_import(temp_path, file.filename),
                )
            return service.index_document(temp_path, file.filename, requested_pages)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            if temp_path and temp_path.exists():
                temp_path.unlink()

    @app.post("/api/evaluate")
    def evaluate(payload: Dict[str, Any]):
        from src.evaluation import evaluate_retrieval, validate_cases
        cases = validate_cases(payload.get("cases", []))
        return evaluate_retrieval(cases, payload.get("results", {}))

    return app


try:
    app = create_app()
except RuntimeError:
    app = None
