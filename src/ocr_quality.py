"""Conservative page-level OCR classification and ingestion gate helpers.

The image checks deliberately prove only a narrow claim: whether a page is
safe to call visually blank.  They do not attempt semantic OCR correction.
Uncertain empty results therefore fail closed as ``ocr_empty_nonblank``.
"""
from __future__ import annotations

import math
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


OCR_PAGE_STATUSES = {
    "success",
    "blank",
    "ocr_empty_nonblank",
    "low_quality",
    "failed",
}
OCR_QUALITY_POLICY_VERSION = "p003-p0-4-v1"


def _ratio(value: int, total: int) -> float:
    return round(value / total, 8) if total else 0.0


def analyze_page_image(image: Any) -> dict[str, Any]:
    """Return conservative visual-content features for an RGB/gray page."""
    array = np.asarray(image)
    if array.size == 0 or array.ndim not in (2, 3):
        raise ValueError("image must be a non-empty 2D or 3D array")
    if array.ndim == 3:
        if array.shape[2] < 3:
            raise ValueError("image must contain at least three color channels")
        rgb = array[..., :3].astype(np.float32)
        gray = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    else:
        gray = array.astype(np.float32)
    if not np.isfinite(gray).all():
        raise ValueError("image contains non-finite pixel values")
    gray = np.clip(gray, 0, 255)
    height, width = gray.shape
    pixel_count = int(gray.size)
    if height < 2 or width < 2:
        raise ValueError("image dimensions are too small for page analysis")

    darkness = 255.0 - gray
    mild_foreground = darkness >= 8.0
    strong_foreground = darkness >= 32.0

    padded = np.pad(mild_foreground, 1, mode="constant", constant_values=False)
    neighbours = np.zeros_like(mild_foreground, dtype=np.uint8)
    for row_offset in range(3):
        for column_offset in range(3):
            if row_offset == 1 and column_offset == 1:
                continue
            neighbours += padded[
                row_offset:row_offset + height,
                column_offset:column_offset + width,
            ]
    clustered = mild_foreground & (neighbours >= 2)

    mild_count = int(mild_foreground.sum())
    strong_count = int(strong_foreground.sum())
    clustered_count = int(clustered.sum())
    gray_std = float(gray.std())

    active_rows = int((clustered.sum(axis=1) >= max(2, int(width * 0.0005))).sum())
    active_columns = int((clustered.sum(axis=0) >= max(2, int(height * 0.0005))).sum())

    # Two independent conservative blank paths are used.  The second admits a
    # handful of isolated scan specks, but never clustered light strokes.
    uniform_blank = gray_std <= 0.5 and mild_count <= max(1, int(pixel_count * 0.000002))
    sparse_noise_blank = (
        gray_std <= 4.0
        and _ratio(mild_count, pixel_count) <= 0.00025
        and _ratio(strong_count, pixel_count) <= 0.00025
        and _ratio(clustered_count, pixel_count) <= 0.00002
        and active_rows <= 2
        and active_columns <= 2
    )
    blank_confirmed = bool(uniform_blank or sparse_noise_blank)

    return {
        "width": int(width),
        "height": int(height),
        "grayStd": round(gray_std, 6),
        "mildForegroundRatio": _ratio(mild_count, pixel_count),
        "strongForegroundRatio": _ratio(strong_count, pixel_count),
        "clusteredForegroundRatio": _ratio(clustered_count, pixel_count),
        "activeRowRatio": _ratio(active_rows, height),
        "activeColumnRatio": _ratio(active_columns, width),
        "blankConfirmed": blank_confirmed,
        "blankRule": "uniform" if uniform_blank else "sparse_isolated_noise" if sparse_noise_blank else None,
    }


def _text_metrics(records: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], list[str], str]:
    structural_errors: list[str] = []
    texts: list[str] = []
    scores: list[float] = []
    for index, item in enumerate(records):
        if not isinstance(item, Mapping):
            structural_errors.append(f"record_{index}_not_mapping")
            continue
        text = item.get("text")
        if not isinstance(text, str):
            structural_errors.append(f"record_{index}_invalid_text")
            continue
        texts.append(text.strip())
        if "score" in item and item.get("score") is not None:
            score = item.get("score")
            if isinstance(score, bool):
                structural_errors.append(f"record_{index}_invalid_score")
            else:
                try:
                    numeric_score = float(score)
                except (TypeError, ValueError):
                    structural_errors.append(f"record_{index}_invalid_score")
                else:
                    if not math.isfinite(numeric_score) or not 0.0 <= numeric_score <= 1.0:
                        structural_errors.append(f"record_{index}_invalid_score")
                    else:
                        scores.append(numeric_score)

    nonempty_lines = [text for text in texts if text]
    compact = "".join("".join(text.split()) for text in nonempty_lines)
    characters = list(compact)
    char_count = len(characters)
    suspicious_count = 0
    symbol_count = 0
    for char in characters:
        category = unicodedata.category(char)
        if char == "\ufffd" or category in {"Cs", "Co", "Cn"} or category == "Cc":
            suspicious_count += 1
        if category.startswith("S"):
            symbol_count += 1

    counts = Counter(characters)
    dominant_ratio = max(counts.values()) / char_count if char_count else 0.0
    longest_run = 0
    current_run = 0
    previous = None
    for char in characters:
        current_run = current_run + 1 if char == previous else 1
        longest_run = max(longest_run, current_run)
        previous = char
    line_counts = Counter(nonempty_lines)
    duplicate_line_count = sum(count - 1 for count in line_counts.values() if count > 1)
    short_line_count = sum(len("".join(line.split())) <= 1 for line in nonempty_lines)
    low_confidence_count = sum(score < 0.45 for score in scores)

    metrics = {
        "recordCount": len(records),
        "nonemptyRecordCount": len(nonempty_lines),
        "characterCount": char_count,
        "suspiciousCharacterRatio": round(suspicious_count / char_count, 6) if char_count else 0.0,
        "symbolRatio": round(symbol_count / char_count, 6) if char_count else 0.0,
        "dominantCharacterRatio": round(dominant_ratio, 6),
        "longestRepeatedRun": longest_run,
        "duplicateLineCount": duplicate_line_count,
        "shortRecordRatio": round(short_line_count / len(nonempty_lines), 6) if nonempty_lines else 0.0,
        "confidenceCount": len(scores),
        "meanConfidence": round(sum(scores) / len(scores), 6) if scores else None,
        "lowConfidenceRatio": round(low_confidence_count / len(scores), 6) if scores else None,
    }
    return metrics, structural_errors, "\n".join(nonempty_lines)


def classify_ocr_page(image: Any, records: Sequence[Mapping[str, Any]] | None) -> dict[str, Any]:
    """Classify one OCR page without claiming semantic transcription truth."""
    try:
        image_metrics = analyze_page_image(image)
    except Exception as exc:
        return {
            "status": "failed",
            "admitted": False,
            "policyVersion": OCR_QUALITY_POLICY_VERSION,
            "reasonCodes": ["image_analysis_failed"],
            "reason": f"{type(exc).__name__}: {exc}",
            "imageMetrics": None,
            "textMetrics": None,
        }

    if records is None or isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        return {
            "status": "failed",
            "admitted": False,
            "policyVersion": OCR_QUALITY_POLICY_VERSION,
            "reasonCodes": ["record_structure_invalid"],
            "reason": "OCR records must be a sequence",
            "imageMetrics": image_metrics,
            "textMetrics": None,
        }

    text_metrics, structural_errors, text = _text_metrics(records)
    if structural_errors:
        return {
            "status": "failed",
            "admitted": False,
            "policyVersion": OCR_QUALITY_POLICY_VERSION,
            "reasonCodes": ["record_structure_invalid"],
            "reason": "; ".join(structural_errors),
            "imageMetrics": image_metrics,
            "textMetrics": text_metrics,
        }

    if not text:
        status = "blank" if image_metrics["blankConfirmed"] else "ocr_empty_nonblank"
        reason_code = "visual_blank_confirmed" if status == "blank" else "ocr_empty_with_visual_content"
        return {
            "status": status,
            "admitted": False,
            "policyVersion": OCR_QUALITY_POLICY_VERSION,
            "reasonCodes": [reason_code],
            "reason": reason_code,
            "imageMetrics": image_metrics,
            "textMetrics": text_metrics,
        }

    quality_reasons: list[str] = []
    char_count = text_metrics["characterCount"]
    if text_metrics["suspiciousCharacterRatio"] >= 0.2:
        quality_reasons.append("suspicious_characters")
    if char_count >= 6 and (
        text_metrics["dominantCharacterRatio"] >= 0.7
        or text_metrics["longestRepeatedRun"] >= 5
    ):
        quality_reasons.append("excessive_character_repetition")
    if (
        text_metrics["nonemptyRecordCount"] >= 8
        and text_metrics["shortRecordRatio"] >= 0.8
    ):
        quality_reasons.append("excessive_fragmentation")
    if (
        text_metrics["duplicateLineCount"] >= 3
        and text_metrics["duplicateLineCount"] * 2 >= text_metrics["nonemptyRecordCount"]
    ):
        quality_reasons.append("excessive_line_repetition")
    if (
        text_metrics["meanConfidence"] is not None
        and text_metrics["meanConfidence"] < 0.25
        and text_metrics["lowConfidenceRatio"] >= 0.8
    ):
        quality_reasons.append("consistently_very_low_confidence")
    if (
        char_count <= 2
        and image_metrics["clusteredForegroundRatio"] >= 0.01
        and image_metrics["activeRowRatio"] >= 0.05
    ):
        quality_reasons.append("text_image_content_mismatch")

    status = "low_quality" if quality_reasons else "success"
    return {
        "status": status,
        "admitted": status == "success",
        "policyVersion": OCR_QUALITY_POLICY_VERSION,
        "reasonCodes": quality_reasons or ["quality_checks_passed"],
        "reason": ", ".join(quality_reasons) if quality_reasons else "quality_checks_passed",
        "imageMetrics": image_metrics,
        "textMetrics": text_metrics,
    }


def summarize_page_gate(blocks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize admission without mutating parsed blocks."""
    report: dict[str, Any] = {
        "policyVersion": OCR_QUALITY_POLICY_VERSION,
        "statusCounts": {status: 0 for status in sorted(OCR_PAGE_STATUSES)},
        "acceptedPages": [],
        "acceptedTextPages": [],
        "interceptedPages": [],
        "failedPages": [],
    }
    for block in blocks:
        page = block.get("page")
        parser_type = block.get("type", "unknown")
        if parser_type != "ocr":
            if (block.get("content") or "").strip():
                report["acceptedPages"].append(page)
                report["acceptedTextPages"].append(page)
            continue

        status = block.get("ocrStatus")
        reason = block.get("ocrQuality", {}).get("reason") if isinstance(block.get("ocrQuality"), Mapping) else None
        if status not in OCR_PAGE_STATUSES:
            status = "failed"
            reason = "missing_ocr_status"
        elif status == "success" and not (block.get("content") or "").strip():
            status = "failed"
            reason = "success_status_without_text"
        report["statusCounts"][status] += 1
        item = {
            "page": page,
            "status": status,
            "source": block.get("source"),
            "reason": reason or block.get("error") or status,
        }
        if status == "success":
            report["acceptedPages"].append(page)
        elif status == "failed":
            report["failedPages"].append(item)
        else:
            report["interceptedPages"].append(item)

    report["acceptedPages"] = sorted({page for page in report["acceptedPages"] if page is not None})
    report["acceptedTextPages"] = sorted({page for page in report["acceptedTextPages"] if page is not None})
    report["acceptedPageCount"] = len(report["acceptedPages"])
    report["interceptedPageCount"] = len(report["interceptedPages"])
    report["failedPageCount"] = len(report["failedPages"])
    return report
