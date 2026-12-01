"""Citation records and provenance validation for generated answers."""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Tuple


REQUIRED_CITATION_FIELDS = ("documentId", "chunkId", "fileName", "source")
PROVENANCE_LOCATION_FIELDS = (
    "pageStart", "pageEnd", "lineStart", "lineEnd", "pages",
    "paragraphIndex", "tableIndex",
)
NAVIGATION_BLOCK_TYPES = {
    "heading", "title", "toc", "table_of_contents", "navigation",
    "page_number", "page-number",
}


def _normalized_text(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or "")).strip()


def _chunk_id(chunk: Dict[str, Any]) -> str:
    metadata = chunk.get("metadata") or {}
    return str(metadata.get("chunkId") or chunk.get("chunkId") or "").strip()


def classify_evidence_role(chunk: Dict[str, Any]) -> str:
    """Classify whether a chunk can support a factual answer.

    Navigation chunks remain useful retrieval candidates, but they must not be
    exposed as factual evidence.  The classification is deliberately based on
    explicit metadata and exact heading/title matches; it does not rewrite or
    otherwise change the existing chunk structure.
    """
    metadata = chunk.get("metadata") or {}
    explicit_role = str(
        chunk.get("evidenceRole") or metadata.get("evidenceRole") or ""
    ).strip().lower()
    if explicit_role in {"content", "navigation"}:
        return explicit_role

    block_type = str(
        metadata.get("blockType") or chunk.get("blockType") or ""
    ).strip().lower()
    if block_type in NAVIGATION_BLOCK_TYPES:
        return "navigation"

    content = str(chunk.get("content") or "").strip()
    normalized_content = _normalized_text(content)
    if not normalized_content:
        return "navigation"

    navigation_labels = {
        _normalized_text(metadata.get(field) or chunk.get(field))
        for field in ("heading", "title", "section", "chapter", "article")
    }
    navigation_labels.discard("")
    if normalized_content in navigation_labels:
        return "navigation"
    if normalized_content.lower() in {"目录", "contents", "tableofcontents"}:
        return "navigation"
    return "content"


def build_evidence_ref_maps(
        chunks: Iterable[Dict[str, Any]],
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Build exact request-local maps in both directions for factual chunks."""
    ref_to_chunk_id: Dict[str, str] = {}
    chunk_id_to_ref: Dict[str, str] = {}
    for chunk in chunks:
        if classify_evidence_role(chunk) != "content":
            continue
        chunk_id = _chunk_id(chunk)
        if not chunk_id or chunk_id in chunk_id_to_ref:
            continue
        ref = f"E{len(ref_to_chunk_id) + 1}"
        ref_to_chunk_id[ref] = chunk_id
        chunk_id_to_ref[chunk_id] = ref
    return ref_to_chunk_id, chunk_id_to_ref


def assign_evidence_refs(chunks: Iterable[Dict[str, Any]]) -> Dict[str, str]:
    """Create a request-local short reference map for model generation.

    The map is deliberately derived only from the current context.  It is
    never persisted or inferred from page numbers.
    """
    ref_to_chunk_id, _chunk_id_to_ref = build_evidence_ref_maps(chunks)
    return ref_to_chunk_id


def resolve_evidence_refs(refs: Iterable[str], ref_map: Dict[str, str]) -> Tuple[List[str], str]:
    """Resolve model-selected E-numbers without guessing or suffix matching."""
    values = list(refs or [])
    if not values:
        return [], "empty_evidence_refs"
    if len(set(values)) != len(values):
        return [], "duplicate_evidence_ref"
    if any(value not in ref_map for value in values):
        return [], "evidence_ref_not_in_request"
    return [ref_map[value] for value in values], "ok"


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
        citation["evidenceRole"] = classify_evidence_role(chunk)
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
    context_by_id = {
        _chunk_id(chunk): chunk for chunk in chunks if _chunk_id(chunk)
    }
    allowed = set(context_by_id)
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
        expected_chunk = context_by_id[chunk_id]
        expected_metadata = expected_chunk.get("metadata") or {}
        for field in REQUIRED_CITATION_FIELDS:
            if str(citation.get(field)) != str(expected_metadata.get(field)):
                return False, f"citation_provenance_mismatch:{field}"
        for field in PROVENANCE_LOCATION_FIELDS:
            if field in citation and citation.get(field) != expected_metadata.get(field):
                return False, f"citation_provenance_mismatch:{field}"
        if citation.get("evidenceRole") != classify_evidence_role(expected_chunk):
            return False, "citation_provenance_mismatch:evidenceRole"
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
    if len(set(references)) != len(references):
        return False, "duplicate_answer_citation"
    allowed = {str(item["chunkId"]) for item in citations}
    if any(reference not in allowed for reference in references):
        return False, "answer_citation_not_in_context"
    selected = [item for item in citations if str(item["chunkId"]) in references]
    if selected and all(item.get("evidenceRole") == "navigation" for item in selected):
        return False, "navigation_only_citation"
    return True, "verified_provenance_only"
