#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
层级化文本切分器
基于章节（第X章）和条款（第X条）进行切分，保留父子关系。
【改造】只做内存切块，移除内置save_blocks，IO交给上层pipeline/scripts
"""
import re
from typing import List, Dict, Any


class HierarchicalTextSplitter:
    def __init__(self,
                 min_chunk_size: int = 50,
                 max_chunk_size: int = 2000,
                 chunk_overlap: int = 200):
        """
        Args:
          min_chunk_size: 子块最小字符数（低于此值将合并到相邻块，暂未实现）
          max_chunk_size: 子块最大字符数（超过此值将按标点切分）
          chunk_overlap: 父子块上下文重叠字符数（暂未使用）
        """
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str) -> List[Dict[str, Any]]:
        """
        主入口：将清洗后的文本切分为带元数据的块列表。
        返回格式：
        [
            {
                "id": 0,
                "type": "parent" 或 "child",
                "level": 0,         # 0=章, 1=条, 2=小节
                "title": "第一章 总纲",
                "content": "...",
                "metadata": {
                    "chapter": "第一章 总纲",
                    "article": "第一条",
                    "section": ""
                },
                "parent_id": None   # 如果是子块，指向父块ID
            }
        ]
        """
        # 1. 按层级切分（得到父块列表）
        parent_blocks = self._split_by_structure(text)

        # 2. 如果父块过长，进一步切分为子块
        final_blocks = []
        for temp_parent_id, parent in enumerate(parent_blocks):
            if len(parent["content"]) > self.max_chunk_size:
                # 传入临时父id，用于子块绑定
                children = self._split_into_children(parent, temp_parent_id)
                # 父块保留，子块追加
                parent["temp_id"] = temp_parent_id
                final_blocks.append(parent)
                final_blocks.extend(children)
            else:
                parent["temp_id"] = temp_parent_id
                final_blocks.append(parent)

        # 3. 重新分配全局真实id，并设置type、清理临时字段
        for real_id, block in enumerate(final_blocks):
            block["id"] = real_id
            if block.get("parent_id") is not None:
                block["type"] = "child"
            else:
                block["type"] = "parent"
            # 删除临时字段
            if "temp_id" in block:
                del block["temp_id"]

        return final_blocks

    def _split_by_structure(self, text: str) -> List[Dict[str, Any]]:
        """
        按“第X章”和“第X条”切分，识别层级。
        返回父块列表（可能仍然很长）。
        """
        # 匹配章节标题（中文数字+“章”）
        chapter_pattern = r'^第[一二三四五六七八九十百]+章\s*(.+)$'
        article_pattern = r'^第[一二三四五六七八九十百]+条\s*(.+)$'

        lines = text.splitlines()
        blocks = []
        current_block = None
        current_metadata = {"chapter": "", "article": "", "section": ""}

        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue

            # 1️⃣ 判断是否为章节标题
            chapter_match = re.match(chapter_pattern, stripped)
            if chapter_match:
                # 保存当前块（如果有内容）
                if current_block:
                    blocks.append(current_block)
                # 开始新章节
                current_metadata = {"chapter": stripped, "article": "", "section": ""}
                current_block = {
                    "type": "parent",
                    "level": 0,
                    "title": stripped,
                    "content": stripped,  # 先存标题，后续追加正文
                    "metadata": current_metadata.copy(),
                    "parent_id": None
                }
                continue

            # 2️⃣ 判断是否为条款标题
            article_match = re.match(article_pattern, stripped)
            if article_match:
                # 保存当前块（如果有内容）
                if current_block:
                    blocks.append(current_block)
                # 开始新条款，继承章节信息
                new_metadata = current_metadata.copy()
                new_metadata["article"] = stripped
                current_block = {
                    "type": "parent",
                    "level": 1,
                    "title": stripped,
                    "content": stripped,
                    "metadata": new_metadata,
                    "parent_id": None
                }
                current_metadata = new_metadata
                continue

            # 3️⃣ 普通正文行：追加到当前块
            if current_block is None:
                # 没有任何标题，则归入默认分类
                current_metadata = {"chapter": "未分类", "article": "", "section": ""}
                current_block = {
                    "type": "parent",
                    "level": 0,
                    "title": "未分类",
                    "content": "",
                    "metadata": current_metadata.copy(),
                    "parent_id": None
                }
            # 追加内容（用换行分隔）
            if current_block["content"]:
                current_block["content"] += "\n" + stripped
            else:
                current_block["content"] = stripped

        # 保存最后一个块
        if current_block:
            blocks.append(current_block)

        return blocks

    def _split_into_children(self, parent: Dict, temp_parent_id: int) -> List[Dict]:
        """
        将过长的父块按句子或固定长度切分为子块。
        """
        parent_content = parent["content"]
        # 先按句子切分（中文标点）
        sentences = re.split(r'(?<=[。？！…])', parent_content)
        sentences = [s.strip() for s in sentences if s.strip()]

        chunks = []
        buffer = []
        buffer_len = 0

        for sent in sentences:
            # 如果单个句子已经超过 max_chunk_size，需要进一步按长度切分
            if len(sent) > self.max_chunk_size:
                # 先保存当前 buffer（如果有）
                if buffer:
                    chunks.append(" ".join(buffer))
                    buffer = []
                    buffer_len = 0
                # 将这个超长句子按固定长度切分
                for i in range(0, len(sent), self.max_chunk_size):
                    sub = sent[i:i + self.max_chunk_size]
                    chunks.append(sub)
                continue

            # 正常句子：尝试加入 buffer
            if buffer_len + len(sent) > self.max_chunk_size and buffer:
                chunks.append(" ".join(buffer))
                buffer = []
                buffer_len = 0
            buffer.append(sent)
            buffer_len += len(sent)

        # 处理剩余 buffer
        if buffer:
            chunks.append(" ".join(buffer))

        # 构造子块列表，绑定临时父ID
        children = []
        for chunk in chunks:
            child = {
                "level": parent["level"] + 1,
                "title": parent["title"],
                "content": chunk,
                "metadata": parent["metadata"].copy(),
                "parent_id": temp_parent_id  # 绑定临时父id
            }
            children.append(child)
        return children
