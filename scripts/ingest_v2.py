"""Bounded V2 page-aware ingestion; pages must be explicitly supplied."""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import ingest_pdf_v2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--pages", required=True, help="逗号分隔的物理页码，例如 1,2,3")
    parser.add_argument("--output", required=True, help="隔离的 V2 chunks JSON 输出路径")
    args = parser.parse_args()
    pages = [int(item) for item in args.pages.split(",") if item.strip()]
    chunks = ingest_pdf_v2(Path(args.pdf), page_numbers=pages, out_chunks_path=args.output)
    print(f"V2 ingestion 完成: pages={pages}, chunks={len(chunks)}, output={args.output}")


if __name__ == "__main__":
    main()
