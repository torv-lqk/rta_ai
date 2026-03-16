# -*- coding: utf-8 -*-
"""多平台热点聚合器 - 并发采集、跨平台去重、综合热度计算"""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_similarity

from hotspot_tracker import HotTopic
from hotspot_tracker.collectors import WeiboCollector, DouyinCollector, XiaohongshuCollector, BaiduCollector

logger = logging.getLogger(__name__)

PLATFORM_WEIGHTS = {
    "douyin": 0.30,
    "weibo": 0.25,
    "xiaohongshu": 0.20,
    "baidu": 0.15,
    "zhihu": 0.10,
}


class HotspotAggregator:
    def __init__(self, sentence_bert_model: str = "paraphrase-multilingual-MiniLM-L12-v2") -> None:
        self.collectors = {
            "weibo": WeiboCollector(),
            "douyin": DouyinCollector(),
            "xiaohongshu": XiaohongshuCollector(),
            "baidu": BaiduCollector(),
        }
        self._sbert = None
        self._sbert_model_name = sentence_bert_model

    def _get_sbert(self):
        if self._sbert is None:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading SBERT model: %s", self._sbert_model_name)
            self._sbert = SentenceTransformer(self._sbert_model_name)
        return self._sbert

    async def collect_all(self) -> list[HotTopic]:
        """并发采集所有平台热点"""
        tasks = [c.collect() for c in self.collectors.values()]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        all_topics = []
        for source, result in zip(self.collectors.keys(), results):
            if isinstance(result, Exception):
                logger.error("Source %s failed: %s", source, result)
                continue
            all_topics.extend(result)

        # 跨平台去重
        deduped = self._dedup(all_topics)

        # 计算综合热度
        self._compute_composite_score(deduped)

        return sorted(deduped, key=lambda t: t.heat_score, reverse=True)

    def _dedup(self, topics: list[HotTopic]) -> list[HotTopic]:
        """跨平台语义去重"""
        if not topics:
            return []

        titles = [t.title for t in topics]
        model = self._get_sbert()
        embeddings = model.encode(titles, normalize_embeddings=True)

        # DBSCAN语义聚类
        distances = 1 - cosine_similarity(embeddings)
        clustering = DBSCAN(eps=0.3, min_samples=1, metric="precomputed").fit(distances)

        merged = []
        for label in set(clustering.labels_):
            cluster = [topics[i] for i in range(len(topics)) if clustering.labels_[i] == label]
            if len(cluster) == 1:
                merged.append(cluster[0])
            else:
                primary = max(cluster, key=lambda t: t.heat_score)
                primary.related_keywords = list(set(
                    kw for t in cluster for kw in [t.title] + t.related_keywords
                ))
                merged.append(primary)

        return merged

    def _compute_composite_score(self, topics: list[HotTopic]) -> None:
        """计算跨平台综合热度"""
        for topic in topics:
            weight = PLATFORM_WEIGHTS.get(topic.source, 0.1)
            base = topic.heat_score * weight

            cross_boost = min(len(topic.related_keywords), 5) * 0.1
            trend_boost = 0.2 if topic.trending_direction == "rising" else 0.0

            topic.heat_score = min(100, base * 100 + cross_boost * 100 + trend_boost * 100)
