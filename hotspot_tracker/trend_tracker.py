# -*- coding: utf-8 -*-
"""趋势时序追踪与突发检测"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TrendPoint:
    score: float
    timestamp: str


@dataclass
class TrendResult:
    trend: str = "no_data"  # rising / falling / stable / no_data
    peak_score: float = 0.0
    current_score: float = 0.0
    points: list[TrendPoint] = None

    def __post_init__(self):
        if self.points is None:
            self.points = []


class TrendTracker:
    """热度时序追踪，基于Redis存储"""

    def __init__(self, redis_client=None) -> None:
        self.redis = redis_client

    @staticmethod
    def _slugify(text: str) -> str:
        import hashlib
        return hashlib.md5(text.encode()).hexdigest()[:12]

    def record_snapshot(self, topics: list) -> None:
        """记录当前时刻的热度快照"""
        if self.redis is None:
            logger.debug("No Redis client, skip recording")
            return

        timestamp = datetime.now(timezone.utc)
        pipe = self.redis.pipeline()

        for topic in topics:
            key = f"trend:{topic.source}:{self._slugify(topic.title)}"
            point = json.dumps({
                "score": topic.heat_score,
                "ts": timestamp.isoformat(),
            })
            pipe.zadd(key, {point: timestamp.timestamp()})
            pipe.expire(key, 30 * 24 * 3600)

        pipe.execute()

    def get_trend(self, source: str, title: str, hours: int = 24) -> TrendResult:
        """获取某热点的趋势"""
        if self.redis is None:
            return TrendResult()

        key = f"trend:{source}:{self._slugify(title)}"
        since = datetime.now(timezone.utc).timestamp() - hours * 3600
        raw = self.redis.zrangebyscore(key, since, "+inf")

        points = []
        for item in raw:
            p = json.loads(item)
            points.append(TrendPoint(score=p["score"], timestamp=p["ts"]))

        if not points:
            return TrendResult()

        scores = [p.score for p in points]
        half = len(scores) // 2

        first_avg = np.mean(scores[:half]) if half > 0 else scores[0]
        second_avg = np.mean(scores[half:]) if half > 0 else scores[-1]

        if second_avg > first_avg * 1.3:
            trend = "rising"
        elif second_avg < first_avg * 0.7:
            trend = "falling"
        else:
            trend = "stable"

        return TrendResult(
            trend=trend,
            peak_score=max(scores),
            current_score=scores[-1],
            points=points,
        )

    def detect_burst(self, source: str, title: str, hours: int = 6) -> bool:
        """CUSUM突变检测"""
        result = self.get_trend(source, title, hours)
        points = result.points

        if len(points) < 10:
            return False

        scores = np.array([p.score for p in points])
        history = scores[:-3]
        recent = scores[-3:]

        mean = np.mean(history)
        std = np.std(history) + 1e-8

        return bool(np.all((recent - mean) / std > 2.0))
