#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文本预处理公共函数
拼接block、去页眉页脚、OCR错别字修复、合并硬换行
"""
import re
from typing import List, Dict, Any, Optional

from src.ocr_quality import summarize_page_gate


def concat_blocks(blocks: List[Dict[str, Any]]) -> str:
    """将所有 block 的 content 按顺序拼接成一个长字符串"""
    full_text = "\n".join(block.get("content", "") for block in blocks)
    return full_text


def remove_header_footer(text: str) -> str:
    """去除单独成行的页眉页脚"""
    header_footer_keywords = [
        "学生手册",
        "广州华商学院",
        "广州華商学院",
        "中华人民共和国宪法",
        "普通高等学校学生管理规定",
        "目录",
    ]
    lines = text.splitlines()
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if any(stripped == kw for kw in header_footer_keywords):
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def fix_ocr_errors(text: str) -> str:
    """修复 OCR 错别字"""
    corrections = {
        "誉目": "目录",
        "十涉": "干涉",
        "严董": "严重",
        "公止": "公正",
        "作整": "作弊",
        "处份": "处分",
        "止当": "正当",
        "舞": "舞弊",
        "蔡看": "察看",
        "止确": "正确",
        "遂步": "逐步",
        "十扰": "干扰",
        "止常": "正常",
        "严董": "严重",
    }
    for wrong, right in sorted(corrections.items(), key=lambda x: -len(x[0])):
        text = text.replace(wrong, right)
    return text


def normalize_structure(text: str) -> str:
    """保留并规范化结构标记（暂不做修改）"""
    return text


def merge_hard_line_breaks_v2(text: str) -> str:
    """合并硬换行：如果一行不以结束标点或结构词结尾，则与后续行合并"""
    lines = text.splitlines()
    new_lines = []
    buffer = []

    end_punct = r'[。！？…：”’]'
    structure_ends = r'(章|条|节|款|则|纲|总则|附则)$'
    structure_starts = r'^第[一二三四五六七八九十百]+[章节条款]'

    for line in lines:
        stripped = line.rstrip()
        if not stripped:
            continue
        buffer.append(stripped)

        if (re.search(end_punct, stripped[-1]) or
                re.search(structure_ends, stripped) or
                re.search(structure_starts, stripped)):
            new_lines.append(" ".join(buffer))
            buffer = []

    if buffer:
        new_lines.append(" ".join(buffer))

    return "\n".join(new_lines)


def full_preprocess_blocks(blocks: List[Dict]) -> str:
    """完整预处理入口：blocks -> 清洗后的纯文本"""
    admitted = [
        block for block in blocks
        if block.get("type") != "ocr" or block.get("ocrStatus") == "success"
    ]
    text = concat_blocks(admitted)
    text = remove_header_footer(text)
    text = fix_ocr_errors(text)
    text = normalize_structure(text)
    text = merge_hard_line_breaks_v2(text)
    return text


def preprocess_page_blocks(
    blocks: List[Dict[str, Any]],
    gate_report: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Clean parsed pages without discarding their page-level provenance.

    The legacy ``full_preprocess_blocks`` API intentionally returns plain text
    and is kept for compatibility.  New ingestion code should use this
    function so every non-empty page remains traceable to the source parser.
    """
    summary = summarize_page_gate(blocks)
    if gate_report is not None:
        gate_report.clear()
        gate_report.update(summary)

    processed = []
    for block in blocks:
        # OCR is fail-closed: only an explicitly classified success page may
        # proceed to splitting, embedding and persistence. Text-layer parser
        # pages are outside this OCR-specific gate and retain prior behavior.
        if block.get("type") == "ocr" and block.get("ocrStatus") != "success":
            continue
        page = block.get("page")
        content = block.get("content", "") or ""
        content = remove_header_footer(content)
        content = fix_ocr_errors(content)
        content = normalize_structure(content)
        content = merge_hard_line_breaks_v2(content)
        if not content.strip():
            continue
        item = dict(block)
        item["content"] = content
        item["page"] = page
        item["parserType"] = block.get("type", "unknown")
        processed.append(item)
    return processed
