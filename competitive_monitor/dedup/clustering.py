# -*- coding: utf-8 -*-
"""素材变体聚类 - DBSCAN"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from sklearn.cluster import DBSCAN

from competitive_monitor.collectors.base import CreativeData
from competitive_monitor.dedup.fingerprint import (
    compute_image_fingerprint,
    compute_video_fingerprint,
    fingerprint_similarity,
)

logger = logging.getLogger(__name__)


class CreativeClusterer:
    """素材变体检测与聚类"""

    def __init__(
        self,
        hash_size: int = 16,
        sim_threshold: float = 0.6,
        eps: float = 0.4,
        min_samples: int = 1,
    ) -> None:
        self.hash_size = hash_size
        self.sim_threshold = sim_threshold
        self.eps = eps
        self.min_samples = min_samples

    def cluster(self, creatives: list[CreativeData]) -> dict[int, list[CreativeData]]:
        """将素材按创意相似度聚类

        Args:
            creatives: 素材列表

        Returns:
            聚类结果 {cluster_id: [CreativeData, ...]}
        """
        if not creatives:
            return {}

        # 计算指纹
        logger.info("Computing fingerprints for %d creatives...", len(creatives))
        fingerprints = {}
        for c in creatives:
            fp = self._compute_fingerprint(c)
            if fp:
                fingerprints[c.ad_id] = fp

        ids = list(fingerprints.keys())
        n = len(ids)
        if n < 2:
            return {0: creatives}

        # 构建相似度矩阵
        sim_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                sim = fingerprint_similarity(fingerprints[ids[i]], fingerprints[ids[j]], threshold=10)
                sim_matrix[i][j] = sim
                sim_matrix[j][i] = sim

        # DBSCAN聚类
        distance_matrix = 1.0 - sim_matrix
        clustering = DBSCAN(
            metric="precomputed",
            eps=self.eps,
            min_samples=self.min_samples,
        ).fit(distance_matrix)

        groups: dict[int, list[CreativeData]] = {}
        id_to_creative = {c.ad_id: c for c in creatives}

        for idx, label in enumerate(clustering.labels_):
            ad_id = ids[idx]
            creative = id_to_creative.get(ad_id)
            if creative:
                groups.setdefault(label, []).append(creative)

        stats = {k: len(v) for k, v in groups.items()}
        logger.info("Clustered into %d groups: %s", len(groups), stats)
        return groups

    def _compute_fingerprint(self, creative: CreativeData):
        """计算素材指纹"""
        # 优先使用视频URL，其次使用图片URL
        if creative.video_urls:
            # 实际场景中会下载到本地再计算
            # 这里返回None作为占位，实际使用时需要先下载素材
            logger.debug("Video fingerprint for %s (requires local file)", creative.ad_id)
            return None
        elif creative.image_urls:
            logger.debug("Image fingerprint for %s (requires local file)", creative.ad_id)
            return None
        else:
            # 基于文本内容的简单指纹
            return self._text_fingerprint(creative.title + creative.text)

    @staticmethod
    def _text_fingerprint(text: str) -> list:
        """基于文本内容的简单特征"""
        import hashlib
        h = hashlib.md5(text.encode()).hexdigest()
        return [h[:16]]
