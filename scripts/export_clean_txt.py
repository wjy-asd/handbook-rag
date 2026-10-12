#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段1：PDF导出清洗纯文本"""
from pathlib import Path
from src.pipeline import export_clean_txt


if __name__ == "__main__":
    PDF_INPUT = Path("data/raw/学生手册（2025年修订）.pdf")
    TXT_OUTPUT = Path("data/processed/cleaned_handbook.txt")
    export_clean_txt(PDF_INPUT, TXT_OUTPUT)
