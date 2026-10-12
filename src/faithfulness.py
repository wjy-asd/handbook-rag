"""Traceable, conservative answer-grounding checks.

This is an evidence screening tool, not a claim of natural-language entailment.
It separates provenance (citation belongs to context) from lexical support and
returns an explicit ``insufficient_evidence`` result when the heuristic cannot
decide. Human review or a validated local NLI judge remains necessary for
formal faithfulness claims.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List


def split_claims(answer: str) -> List[str]:
    return [part.strip() for part in re.split(r"[。！？!?；;\n]+", answer or "") if part.strip()]


def _normalise(text: str) -> str:
    return re.sub(r"\s+", "", str(text or "")).lower()


def _claim_terms(claim: str) -> List[str]:
    text = _normalise(claim)
    terms = re.findall(r"[\u4e00-\u9fff]{2,}|[a-z0-9]+", text)
    return [term for term in terms if term not in {"根据", "学生手册", "说明", "内容"}]


def check_claim_support(claim: str, evidence: Iterable[str]) -> Dict[str, Any]:
    evidence_text = _normalise(" ".join(evidence))
    terms = _claim_terms(claim)
    if not terms:
        return {"claim": claim, "status": "insufficient_evidence", "matchedTerms": []}
    matched = [term for term in terms if term in evidence_text]
    # Conservative threshold: a short claim needs all terms; a longer claim
    # needs most terms. This intentionally prefers abstention over hallucinated support.
    required = len(terms) if len(terms) <= 3 else max(2, int(len(terms) * 0.6 + 0.5))
    status = "supported" if len(matched) >= required else "insufficient_evidence"
    return {"claim": claim, "status": status, "matchedTerms": matched, "terms": terms}


def evaluate_answer_grounding(
        answer: str,
        cited_chunks: Iterable[Dict[str, Any]],
        valid_citation_ids: Iterable[str],
) -> Dict[str, Any]:
    chunks = list(cited_chunks)
    allowed = {str(item.get("chunkId")) for item in chunks if item.get("chunkId")}
    requested = [str(item) for item in valid_citation_ids]
    provenance_ok = bool(requested) and all(item in allowed for item in requested)
    evidence = [str(item.get("content", "")) for item in chunks if str(item.get("chunkId")) in requested]
    claims = [check_claim_support(claim, evidence) for claim in split_claims(answer)]
    if not provenance_ok:
        overall = "insufficient_evidence"
    elif claims and all(item["status"] == "supported" for item in claims):
        overall = "supported"
    else:
        overall = "insufficient_evidence"
    return {
        "overallStatus": overall,
        "provenanceValid": provenance_ok,
        "claims": claims,
        "unsupportedClaims": [item["claim"] for item in claims if item["status"] != "supported"],
        "method": "conservative_lexical_screening",
        "requiresHumanReview": True,
    }
