"""Page-preserving document ingestion helpers.

This module composes the existing parser, cleaning and hierarchical splitter
without reading or writing project data by itself. Callers decide where to
persist the returned chunks.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from src.preprocess import preprocess_page_blocks
from src.splitter import HierarchicalTextSplitter


def sha256_file(path: Union[str, Path], chunk_size: int = 1024 * 1024) -> str:
    """Calculate a file hash using bounded reads."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while data := stream.read(chunk_size):
            digest.update(data)
    return digest.hexdigest()


def document_id_for(file_name: str, document_hash: Optional[str] = None) -> str:
    """Create a stable document ID without exposing the local absolute path."""
    basis = document_hash or file_name
    return "doc-" + hashlib.sha256(basis.encode("utf-8")).hexdigest()[:20]


def normalized_chunk_hash(content: str) -> str:
    normalized = " ".join(content.split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def build_page_aware_chunks(
        blocks: List[Dict[str, Any]],
        file_name: str,
        source: Optional[str] = None,
        document_id: Optional[str] = None,
        document_hash: Optional[str] = None,
        splitter: Optional[HierarchicalTextSplitter] = None,
        gate_report: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Return cleaned, structure-aware chunks with complete provenance."""
    document_id = document_id or document_id_for(file_name, document_hash)
    splitter = splitter or HierarchicalTextSplitter()
    page_blocks = preprocess_page_blocks(blocks, gate_report=gate_report)
    chunks = splitter.split_page_blocks(
        page_blocks,
        document_id=document_id,
        file_name=file_name,
        source=source or file_name,
    )
    for chunk in chunks:
        chunk_hash = normalized_chunk_hash(chunk["content"])
        chunk["chunkHash"] = chunk_hash
        chunk["documentHash"] = document_hash or ""
        chunk["metadata"]["chunkHash"] = chunk_hash
        chunk["metadata"]["documentHash"] = document_hash or ""
    return chunks
