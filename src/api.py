"""Optional FastAPI HTTP adapter for the shared RAG components.

FastAPI is intentionally imported lazily so the core library remains usable in
the existing OCR/Chroma environment when the web extra is not installed.
"""
from __future__ import annotations

import os
import json
import io
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from src.agent_graph import run_agent_state, configure_retriever
from src.document_manager import DocumentManager
from src.reranker import RerankerError
from src.runtime_config import get_poppler_path
from pydantic import BaseModel, Field

try:
    from fastapi import FastAPI, File, Header, HTTPException, UploadFile
    from fastapi.staticfiles import StaticFiles
    from fastapi.responses import JSONResponse, Response
    FASTAPI_AVAILABLE = True
except ImportError:
    FastAPI = File = Header = HTTPException = UploadFile = JSONResponse = Response = StaticFiles = None
    FASTAPI_AVAILABLE = False


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    chat_history: Optional[List[Dict[str, Any]]] = None
    max_retrieval_attempts: int = Field(default=2, ge=1, le=5)
    strategy: str = Field(default="vector_only")
    document_ids: List[str] = Field(default_factory=list)
    session_id: Optional[str] = None


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)
    strategy: str = Field(default="vector_only")
    document_ids: List[str] = Field(default_factory=list)


def create_app(manager: Optional[DocumentManager] = None):
    if not FASTAPI_AVAILABLE:
        raise RuntimeError("FastAPI extra 未安装，请安装 requirements 的 web 依赖")

    service = manager or DocumentManager(
        root=os.getenv("RAG_SERVICE_ROOT", "artifacts/service_v2"),
        max_pages=int(os.getenv("RAG_MAX_PAGES_PER_UPLOAD", "3")),
    )
    app = FastAPI(title="Local Multi-Document RAG", version="0.1.0")
    sessions_path = service.root / "conversations.json"
    sessions_lock = threading.Lock()

    def load_sessions():
        if not sessions_path.exists():
            return {}
        try:
            return json.loads(sessions_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def save_sessions(value):
        temporary = sessions_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(sessions_path)

    def _document_record(document_id: str):
        record = service.registry.get(document_id)
        if record is None:
            raise HTTPException(status_code=404, detail="document not found")
        return record

    def _source_path(document_id: str) -> Optional[Path]:
        """Resolve a source only from server-owned registry/job metadata."""
        _document_record(document_id)
        root = service.root.resolve()
        for job in service.jobs.values():
            if job.get("documentId") != document_id or not job.get("sourcePath"):
                continue
            candidate = Path(job["sourcePath"]).resolve()
            try:
                candidate.relative_to(root)
            except ValueError:
                continue
            if candidate.is_file():
                return candidate
        return None

    def _chunk_record(document_id: str, chunk_id: str):
        _document_record(document_id)
        chunk_file = (service.root / f"{document_id}.chunks.json").resolve()
        try:
            chunk_file.relative_to(service.root.resolve())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="invalid source locator") from exc
        if not chunk_file.is_file():
            raise HTTPException(status_code=404, detail="source text is unavailable")
        try:
            chunks = json.loads(chunk_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=503, detail="source index cannot be read") from exc
        for chunk in chunks:
            metadata = chunk.get("metadata") or {}
            if str(metadata.get("chunkId")) == str(chunk_id):
                return chunk
        raise HTTPException(status_code=404, detail="chunk not found")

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
        if not request.document_ids:
            raise HTTPException(status_code=400, detail="请先选择至少一个 Ready 文档")
        try:
            backend = service.retriever(request.strategy, request.document_ids or None)
        except (ValueError, RerankerError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with sessions_lock:
            sessions = load_sessions()
        session_id = request.session_id or str(uuid4())
        history = request.chat_history if request.chat_history is not None else sessions.get(session_id, {}).get("messages", [])
        state = run_agent_state(request.query, history, request.max_retrieval_attempts, backend)
        candidate_sources = state.get("citations") or []
        supporting_ids = set(state.get("answer_citation_ids") or [])
        supporting_sources = [item for item in candidate_sources
                              if str(item.get("chunkId")) in supporting_ids]
        messages = history + [
            {"role": "user", "content": request.query},
            {"role": "assistant", "content": state["final_answer"], "citations": supporting_sources},
        ]
        sessions[session_id] = {"sessionId": session_id, "documentIds": request.document_ids, "messages": messages}
        with sessions_lock:
            save_sessions(sessions)
        return {
            "requestId": x_request_id or str(uuid4()),
            "sessionId": session_id,
            "answer": state["final_answer"],
            "structuredAnswer": {
                "answer": state["final_answer"],
                "status": state.get("answer_status") or state.get("answer_citation_status"),
                "citationRefs": state.get("answer_citation_refs") or [],
                "citationChunkIds": state.get("answer_citation_ids") or [],
                "candidateSources": candidate_sources,
                "supportingCitations": supporting_sources,
                "failureReason": state.get("failure_reason"),
            },
            "chatHistory": messages,
            "citations": candidate_sources,
            "supportingCitations": supporting_sources,
            "citationStatus": state.get("citation_status"),
            "answerCitationStatus": state.get("answer_citation_status"),
            "failureReason": state.get("failure_reason"),
        }

    @app.post("/api/retrieve")
    def retrieve(request: RetrieveRequest):
        if not request.document_ids:
            raise HTTPException(status_code=400, detail="请先选择至少一个 Ready 文档")
        try:
            backend = service.retriever(request.strategy, request.document_ids or None)
            return {"results": backend.retrieve(request.query, request.top_k), "strategy": request.strategy}
        except (ValueError, RerankerError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/documents")
    def documents():
        return {"documents": service.list_documents()}

    @app.get("/api/conversations")
    def conversations():
        return {"conversations": list(load_sessions().values())}

    @app.post("/api/conversations")
    def create_conversation(payload: Dict[str, Any] = None):
        value = payload or {}
        session_id = str(uuid4())
        sessions = load_sessions()
        sessions[session_id] = {"sessionId": session_id, "title": value.get("title", "新建对话"), "documentIds": value.get("documentIds", []), "messages": []}
        save_sessions(sessions)
        return sessions[session_id]

    @app.get("/api/conversations/{session_id}")
    def conversation(session_id: str):
        value = load_sessions().get(session_id)
        if value is None:
            raise HTTPException(status_code=404, detail="conversation not found")
        return value

    @app.get("/api/imports")
    def imports():
        return {"imports": service.list_imports()}

    @app.get("/api/imports/{job_id}")
    def import_status(job_id: str):
        job = service.get_import(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="import job not found")
        return job

    @app.get("/api/sources/{document_id}/text")
    def source_text(document_id: str, chunk_id: str):
        chunk = _chunk_record(document_id, chunk_id)
        metadata = chunk.get("metadata") or {}
        return {
            "documentId": document_id,
            "chunkId": metadata.get("chunkId"),
            "documentName": metadata.get("fileName") or metadata.get("source"),
            "previewType": "text" if metadata.get("fileType") != "pdf" else "pdf_page",
            "metadata": metadata,
            "text": chunk.get("content", ""),
        }

    @app.get("/api/sources/{document_id}/pages/{page}")
    def source_page(document_id: str, page: int):
        record = _document_record(document_id)
        if str(record.get("fileType", "pdf")).lower() != "pdf":
            raise HTTPException(status_code=400, detail="只有 PDF 文档支持原始页面预览")
        if page < 1:
            raise HTTPException(status_code=400, detail="page 必须从 1 开始")
        source = _source_path(document_id)
        if source is None:
            raise HTTPException(status_code=404, detail="原始 PDF 不可用")
        try:
            from pdf2image import convert_from_path
            poppler_path = get_poppler_path()
            render_options = {}
            if poppler_path:
                render_options["poppler_path"] = poppler_path
            images = convert_from_path(str(source), dpi=150, first_page=page,
                                       last_page=page, fmt="png", thread_count=1,
                                       timeout=30, **render_options)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"PDF 页面渲染不可用: {type(exc).__name__}") from exc
        if not images:
            raise HTTPException(status_code=404, detail="PDF 页面不存在")
        output = io.BytesIO()
        images[0].save(output, format="PNG")
        return Response(content=output.getvalue(), media_type="image/png",
                        headers={"Cache-Control": "private, max-age=60"})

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

    frontend_dir = Path(__file__).resolve().parents[1] / "frontend"
    if frontend_dir.exists():
        app.mount("/app", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
    return app


try:
    app = create_app()
except RuntimeError:
    app = None
