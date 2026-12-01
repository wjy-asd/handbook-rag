#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一流水线封装：4个标准阶段（修正版）
1. export_clean_txt：PDF → 清洗纯文本
2. export_blocks：纯文本 → 结构化blocks json
3. import_blocks_to_db：blocks → 向量化入库Chroma（直接使用blocks，不再二次切分）
"""
import json
from pathlib import Path
from src.parser import smart_parse_pdf
from src.parser import smart_parse_pdf_pages
from src.preprocess import full_preprocess_blocks
from src.splitter import HierarchicalTextSplitter
from src.document_ingestion import build_page_aware_chunks
from src.embedding import OllamaEmbedding
from src.vector_store import ChromaStore


def export_clean_txt(pdf_path: str | Path, out_txt_path: str | Path) -> str:
    """阶段1：PDF解析 → blocks列表 → 完整清洗 → cleaned_handbook.txt"""
    block_list = smart_parse_pdf(str(pdf_path))
    clean_text = full_preprocess_blocks(block_list)

    out_txt = Path(out_txt_path)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(clean_text)
    print(f"✅ 清洗文本已保存：{out_txt}")
    return clean_text


def export_blocks(txt_path: str | Path, out_blocks_path: str | Path):
    """阶段2：清洗txt → 分层结构化blocks json"""
    txt_path = Path(txt_path)
    with open(txt_path, "r", encoding="utf-8") as f:
        text = f.read()

    splitter = HierarchicalTextSplitter()
    blocks = splitter.split_text(text)

    out_blocks = Path(out_blocks_path)
    out_blocks.parent.mkdir(parents=True, exist_ok=True)
    with open(out_blocks, "w", encoding="utf-8") as f:
        json.dump(blocks, f, ensure_ascii=False, indent=2)
    print(f"✅ 结构化blocks已保存：{out_blocks}")
    return blocks


def import_blocks_to_db(blocks_path: str | Path):
    """
    阶段3：直接读取blocks.json → 批量向量化 → Chroma入库
    替代原export_chunks + import_chunks_to_db的冗余流程
    """
    json_path = Path(blocks_path)
    with open(json_path, "r", encoding="utf-8") as f:
        blocks = json.load(f)

    embedder = OllamaEmbedding()
    # 提取所有block的纯文本内容
    texts = [b["content"] for b in blocks]
    embeddings = embedder.embed_documents(texts)

    db = ChromaStore()
    db.add_documents(blocks, embeddings)  # blocks结构包含所有必要字段
    print(f"✅ 入库完成，共 {len(blocks)} 条切片（基于章节/条款切分）")
    return blocks


def ingest_pdf_v2(
        pdf_path: str | Path,
        file_name: str | None = None,
        page_numbers: list[int] | None = None,
        source: str | None = None,
        document_id: str | None = None,
        document_hash: str | None = None,
        out_chunks_path: str | Path | None = None,
        gate_report: dict | None = None,
):
    """Bounded V2 entry point; selected physical pages are mandatory."""
    if not page_numbers:
        raise ValueError("V2 ingestion 必须显式提供 page_numbers")
    pdf_path = Path(pdf_path)
    file_name = file_name or pdf_path.name
    blocks = smart_parse_pdf_pages(str(pdf_path), page_numbers)
    chunks = build_page_aware_chunks(
        blocks,
        file_name=file_name,
        source=source or str(pdf_path),
        document_id=document_id,
        document_hash=document_hash,
        gate_report=gate_report,
    )
    if out_chunks_path is not None:
        output = Path(out_chunks_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as stream:
            json.dump(chunks, stream, ensure_ascii=False, indent=2)
    return chunks


# 以下为废弃函数（保留以免旧脚本报错，但不再使用）
def export_chunks(blocks_path: str | Path, out_chunks_path: str | Path):
    """已废弃：请使用 import_blocks_to_db 直接入库"""
    raise NotImplementedError("此函数已废弃，请改用 import_blocks_to_db")


def import_chunks_to_db(chunks_path: str | Path):
    """已废弃：请使用 import_blocks_to_db 直接入库"""
    raise NotImplementedError("此函数已废弃，请改用 import_blocks_to_db")
