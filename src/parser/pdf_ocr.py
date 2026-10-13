#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
独立OCR解析脚本，由env_ocr环境执行
pdf图片OCR识别，批量处理指定页码
"""
import sys
import json
import numpy as np
import traceback
from pdf2image import convert_from_path
from paddleocr import PaddleOCR


# PaddleOCR is deliberately lazy-loaded. Importing this module must not
# initialize a model or download/cache OCR assets.
ocr_engine = None


def _get_ocr_engine():
    global ocr_engine
    if ocr_engine is None:
        # use_logger=False 关闭ppocr所有DEBUG日志
        ocr_engine = PaddleOCR(use_angle_cls=True, lang="ch", use_gpu=False, use_logger=False)
    return ocr_engine


def ocr_pdf_spec_pages(pdf_path: str, target_pages: list[int]) -> list[dict]:
    blocks = []
    block_id = 0
    total_count = len(target_pages)
    try:
        # Convert each requested page independently. A range conversion plus
        # zip(target_pages, images) mis-maps non-contiguous pages such as
        # [2, 5, 8].
        page_img_map = {}
        for page_no in target_pages:
            images = convert_from_path(
                pdf_path,
                first_page=page_no,
                last_page=page_no
            )
            if images:
                page_img_map[page_no] = images[0]
    except Exception as e:
        # 批量转图整体失败（如PDF加密、文件损坏、poppler报错）
        err_msg = f"批量转图失败 {str(e)}\n{traceback.format_exc()}"
        print(err_msg, file=sys.stderr, flush=True)
        # 整批转图失败时：所有页面返回空ocr文本，继续流程不崩溃
        for idx, page_no in enumerate(target_pages, start=1):
            print(f"本批进度 {idx}/{total_count} 正在处理页码 {page_no}", file=sys.stderr, flush=True)
            blocks.append({
                "block_id": block_id,
                "page": page_no,
                "content": "",
                "type": "ocr",
                "error": err_msg,
            })
            block_id += 1
        return blocks

    # 逐页识别，单页出错跳过
    for idx, page_no in enumerate(target_pages, start=1):
        print(f"本批进度 {idx}/{total_count} 正在处理页码 {page_no}", file=sys.stderr, flush=True)
        page_text = ""
        try:
            img_pil = page_img_map[page_no]
            img_np = np.array(img_pil)
            result = _get_ocr_engine().ocr(img_np, cls=True)

            if result is not None:
                for res in result:
                    if res is None:
                        continue
                    for line in res:
                        text = line[1][0]
                        page_text += text + "\n"
        except Exception as e:
            err_msg = f"第{page_no}页OCR失败 {str(e)}\n{traceback.format_exc()}"
            print(err_msg, file=sys.stderr, flush=True)
            page_text = ""  # 失败返回空文本
            page_error = str(e)
        else:
            page_error = None

        block = {
            "block_id": block_id,
            "page": page_no,
            "content": page_text.strip(),
            "type": "ocr"
        }
        if page_error:
            block["error"] = page_error
        blocks.append(block)
        block_id += 1
    return blocks


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(json.dumps([]))
        sys.exit(1)
    pdf_file = sys.argv[1]
    page_str = sys.argv[2]
    try:
        target_page_list = [int(p) for p in page_str.split(",")]
    except Exception as e:
        print(f"页码参数解析失败 {e}", file=sys.stderr, flush=True)
        print(json.dumps([]))
        sys.exit(1)

    print(f"批次处理 {target_page_list[0]} ~ {target_page_list[-1]} 页", file=sys.stderr, flush=True)
    res_blocks = ocr_pdf_spec_pages(pdf_file, target_page_list)
    # stdout 只输出最终JSON，所有日志走stderr，防止上层解析污染
    print(json.dumps(res_blocks, ensure_ascii=False))
