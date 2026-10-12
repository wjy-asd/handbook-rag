"""Exercise the multi-format API over real localhost HTTP."""
from __future__ import annotations

import json
import os
import tempfile
import zipfile
from pathlib import Path

import httpx


DOCX_XML = '''<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>
<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>申请材料</w:t></w:r></w:p>
<w:p><w:r><w:t>学生应提交申请表。</w:t></w:r></w:p>
<w:tbl><w:tr><w:tc><w:p><w:r><w:t>材料</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>要求</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
</w:body></w:document>'''


def main() -> None:
    base = os.getenv("RAG_HTTP_BASE", "http://127.0.0.1:8780")
    root = Path(tempfile.mkdtemp(prefix="rag-http-"))
    try:
        txt = root / "notice.txt"
        txt.write_text("奖学金申请\n\n申请表应填写完整。", encoding="utf-8")
        md = root / "guide.md"
        md.write_text("# 住宿管理\n\n## 申请\n\n住宿申请遵守学校规定。", encoding="utf-8")
        docx = root / "application.docx"
        with zipfile.ZipFile(docx, "w") as archive:
            archive.writestr("word/document.xml", DOCX_XML)
        pdf = Path("data/raw/学生手册（2025年修订）.pdf")
        with httpx.Client(timeout=180) as client:
            output = {"health": client.get(f"{base}/health").json(),
                      "ready": client.get(f"{base}/ready").json(), "uploads": []}
            for path, extra in ((pdf, {"pages": "20"}), (docx, {}), (txt, {}), (md, {})):
                with path.open("rb") as stream:
                    response = client.post(f"{base}/api/documents", files={"file": (path.name, stream)}, params=extra)
                output["uploads"].append({"file": path.name, "status": response.status_code, "body": response.json()})
            with txt.open("rb") as stream:
                duplicate = client.post(f"{base}/api/documents", files={"file": ("renamed.txt", stream)})
            output["duplicate"] = {"status": duplicate.status_code, "body": duplicate.json()}
            output["retrieve"] = client.post(f"{base}/api/retrieve", json={"query": "申请表填写完整", "strategy": "hybrid", "top_k": 5}).json()
            output["chat"] = client.post(f"{base}/api/chat", json={"query": "申请表填写完整", "strategy": "hybrid", "max_retrieval_attempts": 1}).json()
            documents = client.get(f"{base}/api/documents").json()["documents"]
            output["deletions"] = []
            for document in documents:
                response = client.delete(f"{base}/api/documents/{document['documentId']}")
                output["deletions"].append({"documentId": document["documentId"], "status": response.status_code})
            output["afterDelete"] = client.get(f"{base}/api/documents").json()
        print(json.dumps(output, ensure_ascii=False, indent=2))
    finally:
        for child in root.iterdir():
            child.unlink()
        root.rmdir()


if __name__ == "__main__":
    main()
