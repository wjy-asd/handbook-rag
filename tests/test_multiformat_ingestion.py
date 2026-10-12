import tempfile
import unittest
import zipfile
from pathlib import Path

from src.multiformat_ingestion import ingest_text_format


class MultiFormatIngestionTests(unittest.TestCase):
    def test_txt_and_markdown_keep_line_and_heading_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            txt = root / "rules.txt"
            txt.write_text("第一段规则\n\n第二段规则", encoding="utf-8-sig")
            chunks = ingest_text_format(txt, "rules.txt", "rules.txt", "d1", "h1")
            self.assertEqual(len(chunks), 2)
            self.assertEqual(chunks[0]["metadata"]["fileType"], "txt")
            md = root / "guide.md"
            md.write_text("# 总则\n\n## 申请\n\n需要提交材料。", encoding="utf-8")
            chunks = ingest_text_format(md, "guide.md", "guide.md", "d2", "h2")
            self.assertEqual(chunks[-1]["metadata"]["headingPath"], ["总则", "申请"])

    def test_docx_order_heading_and_table(self):
        xml = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
        <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>
        <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>申请流程</w:t></w:r></w:p>
        <w:p><w:r><w:t>请准备材料。</w:t></w:r></w:p>
        <w:tbl><w:tr><w:tc><w:p><w:r><w:t>材料</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>要求</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
        </w:body></w:document>'''
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "guide.docx"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("word/document.xml", xml)
            chunks = ingest_text_format(path, "guide.docx", "guide.docx", "d3", "h3")
            self.assertEqual([item["content"] for item in chunks], ["申请流程", "请准备材料。", "材料 | 要求"])
            self.assertEqual(chunks[2]["metadata"]["blockType"], "table")
            self.assertEqual(chunks[1]["metadata"]["headingPath"], ["申请流程"])
            self.assertNotIn("pageStart", chunks[0]["metadata"])


if __name__ == "__main__":
    unittest.main()
