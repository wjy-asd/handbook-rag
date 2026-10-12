#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阶段3（替代）：直接读取 blocks.json → 向量化入库 Chroma
不再需要 export_chunks 和 import_chunks_to_db
"""
from pathlib import Path
from src.pipeline import import_blocks_to_db

if __name__ == "__main__":
    BLOCK_INPUT = Path("data/processed/student_handbook_blocks.json")
    import_blocks_to_db(BLOCK_INPUT)