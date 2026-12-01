"""Run the bounded real-PaddleOCR acceptance evidence for P003 batch 3."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pdf2image import convert_from_path

from src.document_ingestion import build_page_aware_chunks
from src.ocr_quality import classify_ocr_page
from src.parser import pdf_ocr
from src.preprocess import preprocess_page_blocks
from src.vector_store_v2 import ChromaV2Store


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while data := stream.read(1024 * 1024):
            digest.update(data)
    return digest.hexdigest()


def make_images(output: Path) -> dict[str, Path]:
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    font = ImageFont.truetype(str(font_path), 42)
    paths: dict[str, Path] = {}

    normal = Image.new("RGB", (1200, 500), "white")
    draw = ImageDraw.Draw(normal)
    draw.text((70, 70), "学生手册 OCR 质量门禁", fill="black", font=font)
    draw.text((70, 180), "请假流程、宿舍管理与校园安全规定", fill="black", font=font)
    draw.text((70, 290), "社会主义法治与诚信教育", fill="black", font=font)
    paths["normal_chinese"] = output / "normal_chinese.png"
    normal.save(paths["normal_chinese"])

    white = Image.new("RGB", (1200, 500), "white")
    paths["pure_white"] = output / "pure_white.png"
    white.save(paths["pure_white"])

    noise_array = np.full((500, 1200, 3), 255, dtype=np.uint8)
    for row, column in [(15, 20), (90, 700), (250, 50), (410, 1100), (330, 520)]:
        noise_array[row, column] = 0
    noise = Image.fromarray(noise_array)
    paths["sparse_noise"] = output / "sparse_noise.png"
    noise.save(paths["sparse_noise"])

    light = Image.new("RGB", (1200, 500), "white")
    draw = ImageDraw.Draw(light)
    draw.text((70, 170), "浅色文字不能被误判为空白页", fill=(238, 238, 238), font=font)
    paths["light_text"] = output / "light_text.png"
    light.save(paths["light_text"])
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--models", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    output = Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=True)
    pdf = Path(args.pdf).resolve()
    models = Path(args.models).resolve()
    model_dirs = {
        "text_detection_model_dir": str(models / "PP-OCRv6_medium_det_infer"),
        "text_recognition_model_dir": str(models / "PP-OCRv6_medium_rec_infer"),
        "textline_orientation_model_dir": str(models / "PP-LCNet_x1_0_textline_ori_infer"),
    }
    for name, directory in model_dirs.items():
        if not Path(directory).is_dir():
            raise FileNotFoundError(f"{name}: {directory}")

    started = time.perf_counter()
    engine = pdf_ocr._create_ocr_engine(major_version=3, model_dirs=model_dirs, device="cpu")
    initialization_seconds = time.perf_counter() - started
    pdf_ocr.ocr_engine = engine
    pdf_ocr.ocr_engine_major_version = 3

    images = make_images(output)
    synthetic_results = {}
    for name, path in images.items():
        image = np.asarray(Image.open(path).convert("RGB"))
        records = pdf_ocr.recognize_image(image, engine=engine, major_version=3)
        quality = classify_ocr_page(image, records)
        synthetic_results[name] = {
            "path": str(path),
            "recordCount": len(records),
            "records": records,
            "quality": quality,
        }

    pages = [1, 2, 4, 10, 87]
    pdf_blocks = pdf_ocr.ocr_pdf_spec_pages(str(pdf), pages)
    gate_report: dict = {}
    preprocessed = preprocess_page_blocks(pdf_blocks, gate_report=gate_report)
    chunks = build_page_aware_chunks(
        pdf_blocks,
        file_name=pdf.name,
        source=pdf.name,
        document_hash=sha256(pdf),
    )

    chroma_path = output / "temporary_chroma"
    store = ChromaV2Store(str(chroma_path), "p003_batch3_quality_gate")
    try:
        store.upsert_chunks(chunks, [[1.0, 0.0] for _ in chunks])
        stored = store.collection.get()
        stored_pages = sorted({
            int(metadata["pageStart"]) for metadata in stored.get("metadatas", [])
        })
        chroma_count = store.count()
    finally:
        if hasattr(store.client, "_system"):
            try:
                store.client._system.stop()
            except (AttributeError, RuntimeError):
                pass

    page10_image = np.asarray(convert_from_path(
        str(pdf), first_page=10, last_page=10
    )[0])
    injected_empty_nonblank = classify_ocr_page(page10_image, [])
    injected_low_quality = classify_ocr_page(
        page10_image,
        [{
            "text": "�������",
            "score": 0.999,
            "box": [[10, 10], [100, 10], [100, 30], [10, 30]],
        }],
    )
    injected_failed = classify_ocr_page(np.array([], dtype=np.uint8), [])

    evidence = {
        "runtime": {
            "paddleocrVersion": pdf_ocr.package_version("paddleocr"),
            "paddlepaddleVersion": pdf_ocr.package_version("paddlepaddle"),
            "initializationSeconds": round(initialization_seconds, 3),
            "device": "cpu",
            "enableMkldnn": False,
            "modelDirectories": model_dirs,
        },
        "sourcePdf": {
            "fileName": pdf.name,
            "sha256": sha256(pdf),
            "pagesTested": pages,
        },
        "synthetic": synthetic_results,
        "pdfBlocks": pdf_blocks,
        "gateReport": gate_report,
        "preprocessed": {
            "pages": [block["page"] for block in preprocessed],
            "recordCount": sum(len(block.get("ocr_records", [])) for block in preprocessed),
            "coordinatesPreserved": all(
                record.get("box") is not None
                for block in preprocessed
                for record in block.get("ocr_records", [])
            ),
        },
        "chunks": {
            "count": len(chunks),
            "pages": sorted({
                page for chunk in chunks for page in chunk["metadata"].get("pages", [])
            }),
            "containsOcrRecords": any("ocr_records" in chunk for chunk in chunks),
        },
        "temporaryChroma": {
            "path": str(chroma_path),
            "count": chroma_count,
            "storedPageStarts": stored_pages,
        },
        "faultInjection": {
            "actualPage10ImageWithEmptyRecords": injected_empty_nonblank,
            "highConfidenceGibberish": injected_low_quality,
            "invalidImage": injected_failed,
        },
    }
    evidence_path = output / "real_paddleocr_quality_validation.json"
    evidence_path.write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = {
        "evidence": str(evidence_path),
        "syntheticStatuses": {
            name: item["quality"]["status"] for name, item in synthetic_results.items()
        },
        "pdfStatuses": {
            str(block["page"]): block.get("ocrStatus") for block in pdf_blocks
        },
        "pdfRecordCounts": {
            str(block["page"]): len(block.get("ocr_records", [])) for block in pdf_blocks
        },
        "gateReport": gate_report,
        "chunkCount": len(chunks),
        "chromaCount": chroma_count,
        "storedPageStarts": stored_pages,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
