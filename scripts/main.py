#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG 项目主入口
流程：PDF → OCR块(JSON) → 文本清洗(TXT) → [后续切分/向量化]
"""
import sys
import json
import argparse
from pathlib import Path

# 将项目根目录添加到 Python 路径（便于直接运行）
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# 统一导入src公共模块（只导入一次，全局复用）
from src.parsers import smart_parse_pdf
from src.preprocess import full_preprocess_blocks


# ==================== 配置 ====================
PDF_PATH = PROJECT_ROOT / "data" / "raw" / "学生手册 (2025年修订).pdf"
JSON_PATH = PROJECT_ROOT / "data" / "processed" / "student_handbook_blocks.json"
TXT_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_handbook.txt"
# =============================================


def step1_parse_pdf():
    """步骤1：如果 JSON 不存在，则解析 PDF 生成 OCR 块"""
    if JSON_PATH.exists():
        print(f"✅ JSON 已存在: {JSON_PATH}")
        return True

    print(f"⏳ JSON 不存在，开始解析 PDF: {PDF_PATH}")
    if not PDF_PATH.exists():
        print(f"❌ PDF 文件不存在: {PDF_PATH}")
        return False

    blocks = smart_parse_pdf(str(PDF_PATH))
    # 保存blocks到json
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(blocks, f, ensure_ascii=False, indent=2)
    print(f"✅ 解析完成，共 {len(blocks)} 个块")
    return True


def step2_clean_text():
    """步骤2：执行文本清洗"""
    if TXT_PATH.exists():
        print(f"✅ 清洗文本已存在: {TXT_PATH}")
        return True

    print("⏳ 开始清洗文本...")
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        blocks = json.load(f)
    clean_text = full_preprocess_blocks(blocks)
    with open(TXT_PATH, "w", encoding="utf-8") as f:
        f.write(clean_text)
    return True


def run_full_pipeline():
    """运行完整流程"""
    print("=" * 60)
    print("🚀 启动 RAG 数据预处理流水线")
    print("=" * 60)

    if not step1_parse_pdf():
        return
    if not step2_clean_text():
        return

    print("=" * 60)
    print("🎉 预处理完成！")
    print(f"📄 清洗后的文本: {TXT_PATH}")
    print("📌 下一步：运行 scripts/export_blocks.py 生成结构化 blocks")
    print("📌 再运行 scripts/import_blocks_to_db.py 直接向量化入库")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-parse", action="store_true", help="仅执行PDF解析，不做文本清洗")
    args = parser.parse_args()

    if args.only_parse:
        step1_parse_pdf()
    else:
        run_full_pipeline()