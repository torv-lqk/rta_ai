# -*- coding: utf-8 -*-
"""百度指数采集"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

import aiohttp

from hotspot_tracker import HotTopic

logger = logging.getLogger(__name__)


class BaiduCollector:
    async def collect(self, keywords: list[str] | None = None, top_n: int = 50) -> list[HotTopic]:
        topics = []
        if not keywords:
            keywords = [
                "AI", "直播", "短剧", "新能源", "跨境电商",
                "大模型", "出海", "私域", "团购", "本地生活",
            ]

        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        }

        async with aiohttp.ClientSession(headers=headers) as session:
            for kw in keywords:
                try:
                    async with session.get(
                        "https://index.baidu.com/api/SearchApi/index",
                        params={"word": kw, "area": 0, "days": 7},
                        timeout=aiohttp.ClientTimeout(total=8),
                    ) as resp:
                        data = await resp.json()
                        avg_index = data.get("data", {}).get("avgIndex", 0)
                        if avg_index > 0:
                            topics.append(HotTopic(
                                source="baidu",
                                title=kw,
                                category="搜索趋势",
                                heat_score=min(100, avg_index / 50000 * 100),
                                url=f"https://index.baidu.com/v2/main/index.html#word={kw}",
                                related_keywords=[kw],
                                discovered_at=datetime.now(timezone.utc).isoformat(),
                            ))
                except Exception as e:
                    logger.debug("Baidu keyword '%s' failed: %s", kw, e)

        topics.sort(key=lambda t: t.heat_score, reverse=True)
        logger.info("Collected %d Baidu index topics", len(topics))
        return topics[:top_n]
