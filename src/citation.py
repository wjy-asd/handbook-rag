"""Citation records and provenance validation for generated answers."""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Tuple


REQUIRED_CITATION_FIELDS = ("documentId", "chunkId", "fileName", "source")


def build_citations(chunks: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    citations = []
    for chunk in chunks:
        metadata = chunk.get("metadata") or {}
        if any(metadata.get(field) in (None, "") for field in REQUIRED_CITATION_FIELDS):
            continue
        citation = {field: metadata[field] for field in REQUIRED_CITATION_FIELDS}
        for field in ("pageStart", "pageEnd", "lineStart", "lineEnd", "headingPath",
                      "pages", "paragraphIndex", "tableIndex", "rowCount", "blockType", "fileType",
                      "chapter", "article", "section", "heading", "style"):
            if metadata.get(field) not in (None, ""):
                citation[field] = metadata[field]
        citation["documentName"] = metadata.get("fileName") or metadata.get("source")
        citation["sectionTitle"] = metadata.get("section") or metadata.get("heading") or ""
        citation["chapterNumber"] = metadata.get("chapter") or ""
        citation["articleNumber"] = metadata.get("article") or ""
        content = str(chunk.get("content") or "").strip()
        citation["evidenceText"] = content[:1200]
        citation["exactQuote"] = citation["evidenceText"]
        heading = str(metadata.get("heading") or metadata.get("title") or "").strip()
        normalized_content = re.sub(r"\s+", "", content)
        normalized_heading = re.sub(r"\s+", "", heading)
        # A heading can navigate to evidence but cannot by itself support a
        # concrete fact. Keep it visible and label its semantic role.
        citation["evidenceRole"] = "navigation" if (
            normalized_heading and normalized_content == normalized_heading
        ) else "content"
        file_type = str(metadata.get("fileType") or "pdf").lower()
        citation["previewType"] = "pdf_page" if file_type == "pdf" else "text"
        citation["sourceLocator"] = {
            "documentId": metadata["documentId"],
            "chunkId": metadata["chunkId"],
            "pageStart": metadata.get("pageStart"),
            "pageEnd": metadata.get("pageEnd"),
            "lineStart": metadata.get("lineStart"),
            "lineEnd": metadata.get("lineEnd"),
        }
        citations.append(citation)
    return citations


def validate_citations(
        citations: Iterable[Dict[str, Any]],
        context_chunks: Iterable[Dict[str, Any]],
) -> Tuple[bool, str]:
    chunks = list(context_chunks)
    allowed = {
        str((chunk.get("metadata") or {}).get("chunkId"))
        for chunk in chunks
        if (chunk.get("metadata") or {}).get("chunkId")
    }
    citation_list = list(citations)
    if not citation_list:
        return False, "no_valid_citations"
    seen = set()
    for citation in citation_list:
        missing = [field for field in REQUIRED_CITATION_FIELDS if citation.get(field) in (None, "")]
        if missing:
            return False, f"missing_fields:{','.join(missing)}"
        chunk_id = str(citation["chunkId"])
        if chunk_id not in allowed:
            return False, "citation_chunk_not_in_context"
        if chunk_id in seen:
            return False, "duplicate_citation_chunk"
        seen.add(chunk_id)
    return True, "ok"


def extract_answer_citation_ids(answer: str) -> List[str]:
    """Extract the explicit citation format requested from the LLM."""
    return re.findall(r"\[(?:chunkId|chunk_id)=([^\]]+)\]", answer or "")


def resolve_citation_ids(citation_ids: Iterable[str], citations: Iterable[Dict[str, Any]]) -> List[str]:
    """Resolve exact IDs or unique long suffixes emitted by small local models."""
    allowed = [str(item["chunkId"]) for item in citations]
    resolved = []
    for raw in citation_ids:
        value = str(raw).strip().rstrip(" ;,，。")
        # Some local models copy the old ``chunkId; location`` display label.
        # Normalize only the unambiguous display suffix; validation still checks
        # the resulting ID against the current context.
        if ";" in value:
            value = value.split(";", 1)[0].strip()
        if value in allowed:
            resolved.append(value)
            continue
        matches = [item for item in allowed if len(value) >= 8 and item.endswith(value)]
        if len(matches) == 1:
            resolved.append(matches[0])
        else:
            resolved.append(value)
    return resolved


def validate_answer_citations(
        answer: str,
        citations: Iterable[Dict[str, Any]],
        citation_ids: Iterable[str] = None,
) -> Tuple[bool, str]:
    """Validate provenance only; this does not prove factual entailment."""
    references = list(citation_ids) if citation_ids is not None else extract_answer_citation_ids(answer)
    if not references:
        return False, "candidate_sources_only"
    allowed = {str(item["chunkId"]) for item in citations}
    if any(reference not in allowed for reference in references):
        return False, "answer_citation_not_in_context"
    return True, "verified_provenance_only"
