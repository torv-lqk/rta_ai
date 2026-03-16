# -*- coding: utf-8 -*-
"""小红书趋势采集"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

import aiohttp

from hotspot_tracker import HotTopic

logger = logging.getLogger(__name__)

DEFAULT_KEYWORDS = [
    "护肤", "穿搭", "减脂", "家居", "职场",
    "副业", "考研", "留学", "装修", "养宠",
]


class XiaohongshuCollector:
    async def collect(self, keywords: list[str] | None = None, top_n: int = 50) -> list[HotTopic]:
        topics = []
        keywords = keywords or DEFAULT_KEYWORDS
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0",
        }

        async with aiohttp.ClientSession(headers=headers) as session:
            for kw in keywords:
                try:
                    async with session.get(
                        "https://edith.xiaohongshu.com/api/sns/v1/search/notes",
                        params={"keyword": kw, "page": 1, "page_size": 1},
                        timeout=aiohttp.ClientTimeout(total=8),
                    ) as resp:
                        data = await resp.json()
                        total = data.get("data", {}).get("total", 0)
                        if total > 0:
                            topics.append(HotTopic(
                                source="xiaohongshu",
                                title=f"小红书趋势: {kw}",
                                category="消费趋势",
                                heat_score=min(100, total / 100_000 * 10),
                                url=f"https://www.xiaohongshu.com/search_result?keyword={kw}",
                                related_keywords=[kw],
                                discovered_at=datetime.now(timezone.utc).isoformat(),
                            ))
                except Exception as e:
                    logger.debug("XHS keyword '%s' failed: %s", kw, e)

        topics.sort(key=lambda t: t.heat_score, reverse=True)
        logger.info("Collected %d Xiaohongshu trends", len(topics))
        return topics[:top_n]
