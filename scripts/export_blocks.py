#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段2：清洗txt导出结构化blocks json"""
from pathlib import Path
from src.pipeline import export_blocks


if __name__ == "__main__":
    TXT_INPUT = Path("data/processed/cleaned_handbook.txt")
    BLOCK_OUTPUT = Path("data/processed/student_handbook_blocks.json")
    export_blocks(TXT_INPUT, BLOCK_OUTPUT)
