"""Build an isolated handbook index with the existing Windows Tesseract binary.

This is intentionally separate from the legacy PaddleOCR adapter so a failed
Paddle runtime cannot silently produce an apparently complete index.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from pdf2image import convert_from_path

from src.document_ingestion import build_page_aware_chunks
from src.embedding import OllamaEmbedding
from src.ocr_quality import OCR_QUALITY_POLICY_VERSION, classify_ocr_page
from src.runtime_config import get_poppler_path, get_setting, get_tesseract_command
from src.vector_store_v2 import ChromaV2Store


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while data := stream.read(1024 * 1024):
            digest.update(data)
    return digest.hexdigest()


def ocr_pages(pdf: Path, pages: list[int]) -> list[dict]:
    poppler = get_poppler_path()
    tesseract = get_tesseract_command(required=True)
    language = str(get_setting(
        "RAG_TESSERACT_LANG", "ocr", "tesseract_lang", default="chi_sim+eng"
    ))
    dpi = int(get_setting("RAG_TESSERACT_DPI", "ocr", "tesseract_dpi", default=150))
    blocks: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="handbook-rag-tesseract-") as temp_dir:
        temp = Path(temp_dir)
        for page in pages:
            block = {
                "block_id": len(blocks), "page": page, "content": "",
                "type": "ocr", "source": str(pdf),
            }
            try:
                images = convert_from_path(
                    str(pdf), dpi=dpi, first_page=page, last_page=page,
                    poppler_path=poppler, fmt="png",
                )
                if not images:
                    raise RuntimeError("Poppler 未生成页面图像")
                image = temp / f"page-{page:04d}.png"
                images[0].save(image, format="PNG")
                output = temp / f"ocr-{page:04d}"
                run = subprocess.run(
                    [tesseract, str(image), str(output), "-l", language, "--psm", "6"],
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                    timeout=180, check=False,
                )
                if run.returncode:
                    raise RuntimeError((run.stderr or run.stdout).strip()[:1000])
                block["content"] = output.with_suffix(".txt").read_text(
                    encoding="utf-8", errors="replace"
                ).strip()
                records = [{"text": block["content"]}] if block["content"] else []
                quality = classify_ocr_page(np.asarray(images[0]), records)
                block["ocrStatus"] = quality["status"]
                block["ocrAdmitted"] = quality["admitted"]
                block["ocrQuality"] = quality
                if quality["status"] == "failed":
                    block["error"] = quality["reason"]
            except Exception as exc:
                block["error"] = str(exc)
                block["ocrStatus"] = "failed"
                block["ocrAdmitted"] = False
                block["ocrQuality"] = {
                    "status": "failed",
                    "admitted": False,
                    "policyVersion": OCR_QUALITY_POLICY_VERSION,
                    "reasonCodes": ["ocr_execution_failed"],
                    "reason": str(exc),
                    "errorType": type(exc).__name__,
                    "imageMetrics": None,
                    "textMetrics": None,
                }
            blocks.append(block)
            print(f"OCR {len(blocks)}/{len(pages)} page={page} chars={len(block['content'])}", flush=True)
    return blocks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--pages", default="all")
    args = parser.parse_args()
    pdf = Path(args.pdf).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.pages == "all":
        import pdfplumber
        with pdfplumber.open(pdf) as document:
            pages = list(range(1, len(document.pages) + 1))
    else:
        pages = sorted({int(item) for item in args.pages.split(",") if item.strip()})
    document_hash = file_hash(pdf)
    blocks = ocr_pages(pdf, pages)
    (out / "ocr_blocks.json").write_text(json.dumps(blocks, ensure_ascii=False, indent=2), encoding="utf-8")
    chunks = build_page_aware_chunks(
        blocks, file_name=pdf.name, source=str(pdf), document_hash=document_hash,
    )
    (out / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    nonempty = [block for block in blocks if block.get("content", "").strip()]
    errors = [block for block in blocks if block.get("error")]
    print(f"BLOCKS={len(blocks)} NONEMPTY={len(nonempty)} ERRORS={len(errors)} CHUNKS={len(chunks)}")
    if not chunks:
        raise RuntimeError("OCR 未产生可索引 chunks，停止，不创建空索引")
    embedder = OllamaEmbedding()
    embeddings = embedder.embed_documents(
        [chunk["content"] for chunk in chunks],
        [chunk["chunkId"] for chunk in chunks],
    )
    store = ChromaV2Store(args.index, args.collection)
    store.upsert_chunks(chunks, embeddings)
    (out / "import_summary.json").write_text(json.dumps({
        "pdf": str(pdf), "pages": pages, "documentHash": document_hash,
        "blocks": len(blocks), "nonemptyBlocks": len(nonempty),
        "errors": len(errors), "chunks": len(chunks), "index": str(Path(args.index).resolve()),
        "collection": args.collection, "ocrBackend": "tesseract",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"INDEX_COUNT={store.count()}")


if __name__ == "__main__":
    main()
