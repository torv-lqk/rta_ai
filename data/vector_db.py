# -*- coding: utf-8 -*-
"""向量数据库 - 基于FAISS的向量检索"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Optional

import faiss
import numpy as np

logger = logging.getLogger(__name__)


class VectorDB:
    """FAISS向量数据库封装"""

    def __init__(self, dimension: int = 768, index_type: str = "IVFFlat", nlist: int = 100) -> None:
        self.dimension = dimension
        self.index_type = index_type
        self.nlist = nlist
        self.index: Optional[faiss.Index] = None
        self.id_map: dict[int, str] = {}
        self.reverse_map: dict[str, int] = {}
        self._next_id = 0

        self._build_index()

    def _build_index(self) -> None:
        if self.index_type == "Flat":
            self.index = faiss.IndexFlatIP(self.dimension)
        elif self.index_type == "IVFFlat":
            quantizer = faiss.IndexFlatIP(self.dimension)
            self.index = faiss.IndexIVFFlat(quantizer, self.dimension, self.nlist)
        elif self.index_type == "HNSW":
            self.index = faiss.IndexHNSWFlat(self.dimension, 32)
        else:
            self.index = faiss.IndexFlatIP(self.dimension)
        logger.info("Built FAISS index: type=%s, dim=%d", self.index_type, self.dimension)

    def add(self, embedding: np.ndarray, doc_id: str) -> None:
        """添加一个向量"""
        vec = np.array([embedding], dtype=np.float32)
        faiss.normalize_L2(vec)
        internal_id = self._next_id
        self.id_map[internal_id] = doc_id
        self.reverse_map[doc_id] = internal_id
        self._next_id += 1
        self.index.add(vec)

    def add_batch(self, embeddings: np.ndarray, doc_ids: list[str]) -> None:
        """批量添加向量"""
        vecs = np.array(embeddings, dtype=np.float32)
        faiss.normalize_L2(vecs)
        start_id = self._next_id
        for i, doc_id in enumerate(doc_ids):
            self.id_map[start_id + i] = doc_id
            self.reverse_map[doc_id] = start_id + i
        self._next_id += len(doc_ids)
        self.index.add(vecs)
        logger.info("Added %d vectors, total: %d", len(doc_ids), self.index.ntotal)

    def search(self, query: np.ndarray, top_k: int = 10) -> list[dict]:
        """搜索最相似的向量"""
        vec = np.array([query], dtype=np.float32)
        faiss.normalize_L2(vec)

        if self.index.ntotal == 0:
            return []

        if isinstance(self.index, faiss.IndexIVFFlat) and not self.index.is_trained:
            self.index.train(vec)
            logger.info("Trained IVFFlat index")

        distances, indices = self.index.search(vec, min(top_k, self.index.ntotal))
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx >= 0 and idx in self.id_map:
                results.append({
                    "doc_id": self.id_map[idx],
                    "score": float(dist),
                })
        return results

    def delete(self, doc_id: str) -> bool:
        """删除向量（重建索引）"""
        if doc_id not in self.reverse_map:
            return False
        del self.reverse_map[doc_id]
        # FAISS不支持高效删除，这里标记为懒删除
        logger.warning("FAISS delete is slow, marked %s for lazy deletion", doc_id)
        return True

    def save(self, path: str) -> None:
        """保存索引和映射到磁盘"""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(p / "index.faiss"))
        with open(p / "id_map.pkl", "wb") as f:
            pickle.dump({"id_map": self.id_map, "reverse_map": self.reverse_map, "next_id": self._next_id}, f)
        logger.info("Saved vector index to %s", path)

    @classmethod
    def load(cls, path: str, dimension: int = 768) -> VectorDB:
        """从磁盘加载索引"""
        p = Path(path)
        db = cls(dimension=dimension)
        db.index = faiss.read_index(str(p / "index.faiss"))
        with open(p / "id_map.pkl", "rb") as f:
            data = pickle.load(f)
        db.id_map = data["id_map"]
        db.reverse_map = data["reverse_map"]
        db._next_id = data["next_id"]
        logger.info("Loaded vector index from %s, total vectors: %d", path, db.index.ntotal)
        return db

    @property
    def total(self) -> int:
        return self.index.ntotal
