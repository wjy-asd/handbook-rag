"""Small, versioned embedding cache for isolated development indexes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import List, Optional


class EmbeddingCache:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def make_key(text: str, model_signature: str, expected_dimension: Optional[int] = None) -> str:
        normalized = " ".join(text.split())
        raw = json.dumps(
            {"text": normalized, "model": model_signature, "dimension": expected_dimension},
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _read(self) -> dict:
        if not self.path.exists():
            return {}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def get(self, text: str, model_signature: str, expected_dimension: Optional[int] = None) -> Optional[List[float]]:
        key = self.make_key(text, model_signature, expected_dimension)
        value = self._read().get(key)
        if value is None:
            return None
        if expected_dimension is not None and len(value) != expected_dimension:
            return None
        return value

    def set(
            self,
            text: str,
            model_signature: str,
            vector: List[float],
            expected_dimension: Optional[int] = None,
    ) -> None:
        if expected_dimension is not None and len(vector) != expected_dimension:
            raise ValueError("缓存向量维度与 expected_dimension 不一致")
        values = self._read()
        values[self.make_key(text, model_signature, expected_dimension)] = vector
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(values, ensure_ascii=False), encoding="utf-8")
        temporary.replace(self.path)
