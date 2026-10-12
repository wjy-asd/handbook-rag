"""Run a bounded real-Ollama/Chroma multi-format lifecycle and clean it up."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.document_manager import DocumentManager


DOCX_XML = '''<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>
<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>申请材料</w:t></w:r></w:p>
<w:p><w:r><w:t>学生应提交身份证明和申请表。</w:t></w:r></w:p>
<w:tbl><w:tr><w:tc><w:p><w:r><w:t>材料</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>要求</w:t></w:r></w:p></w:tc></w:tr>
<w:tr><w:tc><w:p><w:r><w:t>申请表</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>填写完整</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
</w:body></w:document>'''


def main() -> None:
    root = Path("artifacts/service_v2/multiformat_e2e")
    fixture = Path(tempfile.mkdtemp(prefix="rag-multiformat-"))
    manager = DocumentManager(root=str(root), max_pages=1)
    records = []
    try:
        txt = fixture / "notice.txt"
        txt.write_text("奖学金申请\n\n申请截止日期为六月三十日。", encoding="utf-8")
        md = fixture / "guide.md"
        md.write_text("# 住宿管理\n\n## 申请\n\n住宿申请应遵守学校规定。", encoding="utf-8")
        docx = fixture / "application.docx"
        with zipfile.ZipFile(docx, "w") as archive:
            archive.writestr("word/document.xml", DOCX_XML)
        pdf = Path("data/raw/学生手册（2025年修订）.pdf")
        records.append(manager.index_document(pdf, "handbook-e2e.pdf", [20]))
        records.append(manager.index_document(docx, docx.name))
        records.append(manager.index_document(txt, txt.name))
        records.append(manager.index_document(md, md.name))
        duplicate = manager.index_document(txt, "renamed-notice.txt")
        results = manager.retriever("hybrid").retrieve("申请表填写完整", top_k=5)
        output = {
            "records": records,
            "duplicate": duplicate,
            "documentsBeforeDelete": manager.list_documents(),
            "query": "申请表填写完整",
            "results": results,
        }
        for record in list(manager.list_documents()):
            manager.delete_document(record["documentId"])
        output["documentsAfterDelete"] = manager.list_documents()
        print(json.dumps(output, ensure_ascii=False, indent=2))
    finally:
        shutil.rmtree(fixture, ignore_errors=True)
        if root.exists():
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
