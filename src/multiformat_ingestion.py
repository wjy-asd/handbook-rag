"""Bounded, structure-aware ingestion for PDF-adjacent text formats.

PDF continues to use the existing page/OCR pipeline. This module handles
DOCX, TXT and Markdown without inventing PDF page numbers. DOCX is read with
the stdlib ZIP/XML stack so the optional web/OCR environments need no new
dependency merely to inspect document structure.
"""
from __future__ import annotations

import hashlib
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List
from xml.etree import ElementTree

from src.document_ingestion import normalized_chunk_hash


SUPPORTED_TEXT_SUFFIXES = {".docx", ".txt", ".md", ".markdown"}
W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _chunk(document_id: str, document_hash: str, file_name: str, source: str,
           file_type: str, content: str, locator: Dict[str, Any], index: int,
           **extra: Any) -> Dict[str, Any]:
    content = content.strip()
    chunk_hash = normalized_chunk_hash(content)
    suffix = hashlib.sha256(f"{index}:{chunk_hash}".encode()).hexdigest()[:20]
    chunk_id = f"{document_id}:parent:{suffix}"
    metadata = {
        "documentId": document_id,
        "documentHash": document_hash,
        "fileName": file_name,
        "fileType": file_type,
        "source": source,
        "chunkId": chunk_id,
        "chunkHash": chunk_hash,
        "parentChunkId": "",
        "chunkType": "parent",
        **locator,
        **extra,
    }
    return {"content": content, "metadata": metadata, "chunkId": chunk_id, "chunkHash": chunk_hash}


def _text_chunks(path: Path, document_id: str, document_hash: str, file_name: str,
                 source: str, file_type: str) -> List[Dict[str, Any]]:
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig")
    chunks = []
    for index, match in enumerate(re.finditer(r"(?ms)([^\n](?:.*?))(?=\n\s*\n|\Z)", text)):
        content = match.group(1).strip()
        if not content:
            continue
        start = text[:match.start(1)].count("\n") + 1
        end = start + content.count("\n")
        heading_path = _markdown_heading_path(text[:match.start(1)]) if file_type == "markdown" else []
        chunks.append(_chunk(document_id, document_hash, file_name, source, file_type, content,
                             {"lineStart": start, "lineEnd": end, "headingPath": heading_path}, index))
    return chunks


def _markdown_heading_path(prefix: str) -> List[str]:
    stack: List[tuple[int, str]] = []
    for line in prefix.splitlines():
        match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if not match:
            continue
        level, title = len(match.group(1)), match.group(2)
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
    return [title for _, title in stack]


def _xml_text(element: ElementTree.Element) -> str:
    return "".join(node.text or "" for node in element.iter(f"{W_NS}t"))


def _docx_chunks(path: Path, document_id: str, document_hash: str,
                 file_name: str, source: str) -> List[Dict[str, Any]]:
    try:
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            if len(infos) > 2000 or sum(item.file_size for item in infos) > 100 * 1024 * 1024:
                raise ValueError("DOCX 解压后资源超过安全限制")
            xml = archive.read("word/document.xml")
    except (zipfile.BadZipFile, KeyError) as exc:
        raise ValueError("DOCX 不是有效的 Office Open XML 压缩包") from exc
    root = ElementTree.fromstring(xml)
    chunks = []
    heading_stack: List[tuple[int, str]] = []
    table_index = 0
    sequence = 0
    body = root.find(f"{W_NS}body")
    if body is None:
        return []
    for child in body:
        if child.tag == f"{W_NS}p":
            content = _xml_text(child).strip()
            if not content:
                continue
            style = child.find(f"{W_NS}pPr/{W_NS}pStyle")
            style_name = style.get(f"{W_NS}val", "") if style is not None else ""
            heading_match = re.search(r"(?:heading|标题)(\d+)", style_name, re.I)
            if heading_match:
                level = int(heading_match.group(1))
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, content))
            chunks.append(_chunk(document_id, document_hash, file_name, source, "docx", content,
                                 {"paragraphIndex": sequence, "headingPath": [x[1] for x in heading_stack],
                                  "style": style_name}, sequence))
            sequence += 1
        elif child.tag == f"{W_NS}tbl":
            rows = []
            for row in child.findall(f"{W_NS}tr"):
                rows.append(" | ".join(_xml_text(cell).strip() for cell in row.findall(f"{W_NS}tc")))
            content = "\n".join(row for row in rows if row.strip())
            if content:
                chunks.append(_chunk(document_id, document_hash, file_name, source, "docx", content,
                                     {"tableIndex": table_index, "rowCount": len(rows),
                                      "headingPath": [x[1] for x in heading_stack],
                                      "blockType": "table"}, sequence))
                sequence += 1
            table_index += 1
    return chunks


def ingest_text_format(path: str | Path, file_name: str, source: str,
                       document_id: str, document_hash: str) -> List[Dict[str, Any]]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".docx":
        return _docx_chunks(path, document_id, document_hash, file_name, source)
    if suffix == ".md" or suffix == ".markdown":
        return _text_chunks(path, document_id, document_hash, file_name, source, "markdown")
    if suffix == ".txt":
        return _text_chunks(path, document_id, document_hash, file_name, source, "txt")
    raise ValueError(f"不支持的文档格式: {suffix}")
