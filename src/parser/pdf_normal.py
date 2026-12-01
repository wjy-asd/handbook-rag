#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PDF常规文本解析，自动区分文本页/OCR页
调用独立env_ocr环境执行pdf_ocr.py
【改造】底层只返回内存数据，移除默认保存json逻辑
"""
import subprocess
import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Optional


_project_root = Path(__file__).resolve().parents[2]
_local_ocr_python = _project_root / "env_ocr" / "Scripts" / "python.exe"
ENV_OCR_PYTHON = os.getenv(
    "RAG_OCR_PYTHON",
    str(_local_ocr_python) if _local_ocr_python.exists() else sys.executable,
)
OCR_MODULE = os.getenv("RAG_OCR_MODULE", "src.parser.pdf_ocr")
OCR_SCRIPT_PATH = os.getenv("RAG_OCR_SCRIPT", "").strip()


def parse_single_page(page) -> Dict:
    """单页解析，提取文本并清洗，统计有效字符"""
    raw_text = page.extract_text() or ""
    clean_text = raw_text.replace("\n", "").replace(" ", "")
    valid_len = len(clean_text)
    return {
        "raw": raw_text,
        "clean": clean_text,
        "valid_len": valid_len
    }


def run_ocr_spec_pages(pdf_path: str, need_ocr_pages: List[int]) -> List[Dict]:
    if not need_ocr_pages:
        return []
    page_arg = ",".join(str(p) for p in need_ocr_pages)
    if not Path(ENV_OCR_PYTHON).is_file():
        raise RuntimeError(
            "OCR Python 不存在；请设置 RAG_OCR_PYTHON 或使用当前 uv 环境"
        )
    cmd = (
        [ENV_OCR_PYTHON, OCR_SCRIPT_PATH, pdf_path, page_arg]
        if OCR_SCRIPT_PATH
        else [ENV_OCR_PYTHON, "-m", OCR_MODULE, pdf_path, page_arg]
    )
    print(f"开始本批OCR 页码 {need_ocr_pages}")

    child_env = os.environ.copy()
    child_env.setdefault("PYTHONIOENCODING", "utf-8")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        cwd=str(_project_root),
        env=child_env,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    all_lines = []
    while True:
        line = proc.stdout.readline()
        if not line and proc.poll() is not None:
            break
        if line:
            line = line.rstrip()
            print(line)
            all_lines.append(line)
    proc.wait(timeout=300)

    if proc.returncode != 0:
        raise RuntimeError(f"OCR子进程异常退出 返回码:{proc.returncode}")
    if not all_lines:
        raise RuntimeError("OCR子进程没有输出任何内容")

    json_data = None
    for line in reversed(all_lines):
        line = line.strip()
        if line.startswith("[") and line.endswith("]"):
            json_data = json.loads(line)
            break
    if json_data is None:
        raise RuntimeError("未在输出中找到OCR结果JSON")
    return json_data


def run_ocr_batch(pdf_path: str, need_ocr_pages: List[int], batch_size=50) -> List[Dict]:
    all_ocr_result = []
    total = len(need_ocr_pages)
    for start in range(0, total, batch_size):
        batch_pages = need_ocr_pages[start:start + batch_size]
        batch_no = start // batch_size + 1
        print(f"\n处理批次 {batch_no}")
        batch_res = run_ocr_spec_pages(pdf_path, batch_pages)
        all_ocr_result.extend(batch_res)
    return all_ocr_result


def smart_parse_pdf(pdf_path: str) -> List[Dict]:
    import pdfplumber
    text_result_map = {}
    ocr_page_list = []

    with pdfplumber.open(pdf_path) as pdf:
        total_page = len(pdf.pages)
        print(f"PDF总页数为{total_page}统计有效字符,判断pdf类型")
        for page_idx, page in enumerate(pdf.pages, start=1):
            info = parse_single_page(page)
            print(f"第{page_idx}页 本页清洗有效字符 {info['valid_len']}")
            if info["valid_len"] >= 100:
                text_result_map[page_idx] = {
                    "page": page_idx,
                    "content": info["raw"],
                    "type": "text"
                }
            else:
                ocr_page_list.append(page_idx)

    ocr_result_list = run_ocr_batch(pdf_path, ocr_page_list, 50)
    final_list = list(text_result_map.values()) + ocr_result_list
    final_list.sort(key=lambda x: x["page"])
    return final_list


def smart_parse_pdf_pages(pdf_path: str, page_numbers: List[int]) -> List[Dict]:
    """Parse only selected physical PDF pages for bounded V2 ingestion."""
    if not page_numbers:
        raise ValueError("page_numbers 不能为空；V2 入口禁止隐式处理完整 PDF")
    requested = sorted(set(int(page) for page in page_numbers))
    text_result_map = {}
    ocr_page_list = []
    import pdfplumber

    with pdfplumber.open(pdf_path) as pdf:
        for page_idx in requested:
            if page_idx < 1 or page_idx > len(pdf.pages):
                raise ValueError(f"页码超出范围: {page_idx}")
            info = parse_single_page(pdf.pages[page_idx - 1])
            if info["valid_len"] >= 100:
                text_result_map[page_idx] = {
                    "page": page_idx,
                    "content": info["raw"],
                    "type": "text",
                }
            else:
                ocr_page_list.append(page_idx)

    final_list = list(text_result_map.values())
    final_list.extend(run_ocr_batch(pdf_path, ocr_page_list, 50))
    return sorted(final_list, key=lambda item: item["page"])


if __name__ == "__main__":
    pass
