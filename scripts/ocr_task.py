# ocr_task.py
import argparse
import json
import sys
sys.path.insert(0, ".")
from parser.pdf_ocr import parse_pdf_with_ocr, save_blocks_to_json

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True)
    args = parser.parse_args()
    blocks = parse_pdf_with_ocr(args.file)
    save_blocks_to_json(blocks)
    print("@@OCR_RESULT_START@@")
    print(json.dumps(blocks, ensure_ascii=False))
    print("@@OCR_RESULT_END@@")
