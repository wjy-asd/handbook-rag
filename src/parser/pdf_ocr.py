#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
独立 OCR 解析脚本，由 OCR 环境执行。

PaddleOCR 2.x 与 3.x 的初始化、调用和结果对象并不兼容，因此这里把
版本差异限制在一个薄适配层内，并向上层返回稳定的 OCR 记录结构。
"""
import json
import math
import sys
import traceback
from collections.abc import Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version as package_version

import numpy as np
from paddleocr import PaddleOCR
from pdf2image import convert_from_path

from src.ocr_quality import OCR_QUALITY_POLICY_VERSION, classify_ocr_page
from src.runtime_config import (
    RuntimeConfigurationError,
    get_ocr_device,
    get_paddle_model_directories,
    get_poppler_path,
)


class OCRCompatibilityError(RuntimeError):
    """PaddleOCR 版本适配、推理或结果解析失败。"""


# 模块导入时不得初始化模型或触发模型下载。
ocr_engine = None
ocr_engine_major_version = None


def _paddleocr_major_version() -> int:
    try:
        raw_version = package_version("paddleocr")
    except PackageNotFoundError as exc:
        raise OCRCompatibilityError("PaddleOCR package metadata is unavailable") from exc

    try:
        major_version = int(raw_version.split(".", 1)[0])
    except (TypeError, ValueError) as exc:
        raise OCRCompatibilityError(
            f"Unable to parse PaddleOCR version: {raw_version!r}"
        ) from exc
    if major_version not in (2, 3):
        raise OCRCompatibilityError(
            f"Unsupported PaddleOCR major version: {raw_version}"
        )
    return major_version


def _create_ocr_engine(
    major_version: int | None = None,
    paddleocr_cls=PaddleOCR,
    model_dirs: Mapping[str, str] | None = None,
    device: str = "cpu",
):
    """按已知版本接口构造 OCR 引擎，不通过试错删除参数。"""
    major_version = major_version or _paddleocr_major_version()
    if major_version == 2:
        if model_dirs:
            raise OCRCompatibilityError(
                "Explicit model directories are not implemented for PaddleOCR v2"
            )
        kwargs = {
            "use_angle_cls": True,
            "lang": "ch",
            "use_gpu": False,
            "show_log": False,
        }
    elif major_version == 3:
        kwargs = {
            "lang": "ch",
            "device": device,
            "use_textline_orientation": True,
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
        }
        # PaddleOCR 3.7 enables MKLDNN by default on CPU. With the installed
        # PaddlePaddle 3.3.1 runtime that path fails while converting a PIR
        # ArrayAttribute. Keep the workaround local to v3 CPU construction;
        # other devices retain PaddleOCR's own backend defaults.
        if device.strip().lower().split(":", 1)[0] == "cpu":
            kwargs["enable_mkldnn"] = False
        if model_dirs:
            allowed = {
                "text_detection_model_dir",
                "text_recognition_model_dir",
                "textline_orientation_model_dir",
            }
            unknown = set(model_dirs) - allowed
            if unknown:
                raise OCRCompatibilityError(
                    f"Unknown PaddleOCR v3 model directory fields: {sorted(unknown)}"
                )
            if not model_dirs.get("text_detection_model_dir") or not model_dirs.get(
                "text_recognition_model_dir"
            ):
                raise OCRCompatibilityError(
                    "PaddleOCR v3 local model override requires detection and recognition directories"
                )
            # 显式指定模型时 lang 会被 PaddleOCR 忽略并产生误导性警告。
            kwargs.pop("lang")
            kwargs.update(model_dirs)
    else:
        raise OCRCompatibilityError(
            f"Unsupported PaddleOCR major version: {major_version}"
        )

    try:
        return paddleocr_cls(**kwargs)
    except Exception as exc:
        raise OCRCompatibilityError(
            f"PaddleOCR v{major_version} initialization failed: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def _get_ocr_engine():
    global ocr_engine, ocr_engine_major_version
    if ocr_engine is None:
        major_version = _paddleocr_major_version()
        try:
            model_dirs = get_paddle_model_directories()
            device = get_ocr_device()
        except RuntimeConfigurationError as exc:
            raise OCRCompatibilityError(str(exc)) from exc
        ocr_engine = _create_ocr_engine(
            major_version=major_version,
            model_dirs=model_dirs,
            device=device,
        )
        ocr_engine_major_version = major_version
    elif ocr_engine_major_version is None:
        ocr_engine_major_version = _paddleocr_major_version()
    return ocr_engine


def _to_builtin(value):
    """把 numpy/PaddleX 值转换为可验证、可 JSON 序列化的 Python 值。"""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return [_to_builtin(item) for item in value]
    if isinstance(value, list):
        return [_to_builtin(item) for item in value]
    return value


def _validate_confidence(value, field: str) -> float:
    value = _to_builtin(value)
    if isinstance(value, bool):
        raise OCRCompatibilityError(f"Invalid {field} confidence: {value!r}")
    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise OCRCompatibilityError(
            f"Invalid {field} confidence: {value!r}"
        ) from exc
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise OCRCompatibilityError(f"Invalid {field} confidence: {value!r}")
    return score


def _sequence(value, field: str) -> list:
    value = _to_builtin(value)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise OCRCompatibilityError(f"{field} must be a sequence")
    return list(value)


def _normalize_v2_records(raw_result) -> list[dict]:
    if raw_result is None:
        return []
    pages = _sequence(raw_result, "PaddleOCR v2 result")
    records = []
    for page_index, page_result in enumerate(pages):
        if page_result is None:
            continue
        lines = _sequence(page_result, f"PaddleOCR v2 page {page_index}")
        for line_index, line in enumerate(lines):
            parts = _sequence(
                line, f"PaddleOCR v2 page {page_index} line {line_index}"
            )
            if len(parts) != 2:
                raise OCRCompatibilityError(
                    "Unknown PaddleOCR v2 line structure: expected [box, [text, score]]"
                )
            box = _sequence(parts[0], "PaddleOCR v2 box")
            text_score = _sequence(parts[1], "PaddleOCR v2 text/score")
            if len(text_score) != 2 or not isinstance(text_score[0], str):
                raise OCRCompatibilityError(
                    "Unknown PaddleOCR v2 text/score structure"
                )
            records.append(
                {
                    "text": text_score[0],
                    "score": _validate_confidence(text_score[1], "PaddleOCR v2"),
                    "box": box,
                    "polygon": box,
                    "boundingBox": None,
                    "order": len(records),
                }
            )
    return records


def _v3_payload(result_item) -> Mapping:
    if isinstance(result_item, Mapping):
        return result_item
    json_value = getattr(result_item, "json", None)
    if callable(json_value):
        json_value = json_value()
    if isinstance(json_value, Mapping):
        payload = json_value.get("res", json_value)
        if isinstance(payload, Mapping):
            return payload
    raise OCRCompatibilityError(
        f"Unknown PaddleOCR v3 result structure: {type(result_item).__name__}"
    )


def _normalize_v3_records(raw_result) -> list[dict]:
    if raw_result is None:
        return []
    result_items = _sequence(raw_result, "PaddleOCR v3 result")
    records = []
    for result_index, result_item in enumerate(result_items):
        if result_item is None:
            continue
        payload = _v3_payload(result_item)
        if "rec_texts" not in payload:
            raise OCRCompatibilityError(
                f"unknown PaddleOCR v3 result structure at index {result_index}: missing rec_texts"
            )
        texts = _sequence(payload["rec_texts"], "rec_texts")
        if not texts:
            for field in ("rec_scores", "rec_polys", "rec_boxes"):
                if field in payload and len(_sequence(payload[field], field)) != 0:
                    raise OCRCompatibilityError(
                        f"PaddleOCR v3 {field} count does not match rec_texts"
                    )
            continue

        if "rec_scores" not in payload:
            raise OCRCompatibilityError("PaddleOCR v3 result is missing rec_scores")
        scores = _sequence(payload["rec_scores"], "rec_scores")
        if len(scores) != len(texts):
            raise OCRCompatibilityError(
                "PaddleOCR v3 rec_scores count does not match rec_texts"
            )

        polygons = None
        boxes = None
        if "rec_polys" in payload:
            polygons = _sequence(payload["rec_polys"], "rec_polys")
            if len(polygons) != len(texts):
                raise OCRCompatibilityError(
                    "PaddleOCR v3 rec_polys count does not match rec_texts"
                )
        if "rec_boxes" in payload:
            boxes = _sequence(payload["rec_boxes"], "rec_boxes")
            if len(boxes) != len(texts):
                raise OCRCompatibilityError(
                    "PaddleOCR v3 rec_boxes count does not match rec_texts"
                )
        if polygons is None and boxes is None:
            raise OCRCompatibilityError(
                "PaddleOCR v3 result is missing rec_polys and rec_boxes"
            )

        for item_index, text in enumerate(texts):
            if not isinstance(text, str):
                raise OCRCompatibilityError(
                    f"PaddleOCR v3 rec_texts[{item_index}] must be a string"
                )
            polygon = _to_builtin(polygons[item_index]) if polygons is not None else None
            bounding_box = _to_builtin(boxes[item_index]) if boxes is not None else None
            records.append(
                {
                    "text": text,
                    "score": _validate_confidence(scores[item_index], "PaddleOCR v3"),
                    "box": polygon if polygon is not None else bounding_box,
                    "polygon": polygon,
                    "boundingBox": bounding_box,
                    "order": len(records),
                }
            )
    return records


def _normalize_ocr_records(raw_result, major_version: int) -> list[dict]:
    if major_version == 2:
        return _normalize_v2_records(raw_result)
    if major_version == 3:
        return _normalize_v3_records(raw_result)
    raise OCRCompatibilityError(
        f"Unsupported PaddleOCR result major version: {major_version}"
    )


def recognize_image(image, engine=None, major_version: int | None = None) -> list[dict]:
    """调用对应版本的真实接口，并返回统一 OCR 记录。"""
    if engine is None:
        engine = _get_ocr_engine()
    if major_version is None:
        major_version = ocr_engine_major_version or _paddleocr_major_version()

    try:
        if major_version == 2:
            raw_result = engine.ocr(image, cls=True)
        elif major_version == 3:
            raw_result = engine.predict(
                image,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=True,
            )
        else:
            raise OCRCompatibilityError(
                f"Unsupported PaddleOCR inference major version: {major_version}"
            )
    except OCRCompatibilityError:
        raise
    except Exception as exc:
        raise OCRCompatibilityError(
            f"PaddleOCR v{major_version} inference failed: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    return _normalize_ocr_records(raw_result, major_version)


def _empty_block(
    block_id: int,
    page_no: int,
    pdf_path: str,
    error: str,
    error_type: str | None = None,
) -> dict:
    return {
        "block_id": block_id,
        "page": page_no,
        "content": "",
        "type": "ocr",
        "source": str(pdf_path),
        "ocr_records": [],
        "ocrStatus": "failed",
        "ocrAdmitted": False,
        "ocrQuality": {
            "status": "failed",
            "admitted": False,
            "policyVersion": OCR_QUALITY_POLICY_VERSION,
            "reasonCodes": ["ocr_execution_failed"],
            "reason": error,
            "errorType": error_type or "OCRExecutionError",
            "imageMetrics": None,
            "textMetrics": None,
        },
        "error": error,
    }


def ocr_pdf_spec_pages(pdf_path: str, target_pages: list[int]) -> list[dict]:
    blocks = []
    block_id = 0
    total_count = len(target_pages)
    for idx, page_no in enumerate(target_pages, start=1):
        print(
            f"本批进度 {idx}/{total_count} 正在处理页码 {page_no}",
            file=sys.stderr,
            flush=True,
        )
        try:
            # Rendering is isolated per page so one corrupt page cannot erase
            # usable OCR results from the rest of the requested batch.
            poppler_path = get_poppler_path()
            render_options = {
                "first_page": page_no,
                "last_page": page_no,
            }
            if poppler_path:
                render_options["poppler_path"] = poppler_path
            images = convert_from_path(pdf_path, **render_options)
            if not images:
                raise OCRCompatibilityError(f"PDF page {page_no} produced no image")
            image = np.array(images[0])
            records = recognize_image(image)
            page_records = [
                {**record, "page": page_no, "source": str(pdf_path)}
                for record in records
            ]
        except Exception as exc:
            err_msg = f"第{page_no}页OCR失败 {exc}\n{traceback.format_exc()}"
            print(err_msg, file=sys.stderr, flush=True)
            blocks.append(
                _empty_block(
                    block_id, page_no, pdf_path, str(exc), type(exc).__name__
                )
            )
        else:
            quality = classify_ocr_page(image, page_records)
            block = {
                "block_id": block_id,
                "page": page_no,
                "content": "\n".join(
                    record["text"] for record in page_records
                ).strip(),
                "type": "ocr",
                "source": str(pdf_path),
                "ocr_records": page_records,
                "ocrStatus": quality["status"],
                "ocrAdmitted": quality["admitted"],
                "ocrQuality": quality,
            }
            if quality["status"] == "failed":
                block["error"] = quality["reason"]
            blocks.append(
                block
            )
        block_id += 1
    return blocks


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(json.dumps([]))
        sys.exit(1)
    pdf_file = sys.argv[1]
    page_str = sys.argv[2]
    try:
        target_page_list = [int(page) for page in page_str.split(",")]
    except Exception as exc:
        print(f"页码参数解析失败 {exc}", file=sys.stderr, flush=True)
        print(json.dumps([]))
        sys.exit(1)

    print(
        f"批次处理 {target_page_list[0]} ~ {target_page_list[-1]} 页",
        file=sys.stderr,
        flush=True,
    )
    result_blocks = ocr_pdf_spec_pages(pdf_file, target_page_list)
    # stdout 只输出最终 JSON，日志走 stderr，避免污染上层解析。
    print(json.dumps(result_blocks, ensure_ascii=False))
