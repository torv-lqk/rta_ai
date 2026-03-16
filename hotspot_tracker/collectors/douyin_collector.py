# -*- coding: utf-8 -*-
"""抖音热榜采集"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

import aiohttp

from hotspot_tracker import HotTopic

logger = logging.getLogger(__name__)


class DouyinCollector:
    async def collect(self, top_n: int = 50) -> list[HotTopic]:
        topics = []
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36",
            "Referer": "https://www.douyin.com/",
        }

        async with aiohttp.ClientSession(headers=headers) as session:
            try:
                async with session.get(
                    "https://www.douyin.com/aweme/v1/web/hot/search/list/",
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as resp:
                    data = await resp.json()
                    for item in data.get("data", {}).get("word_list", [])[:top_n]:
                        topics.append(HotTopic(
                            source="douyin",
                            title=item.get("word", "").strip(),
                            category=item.get("event_time", ""),
                            heat_score=min(100, item.get("hot_value", 0) / 10_000_000 * 100),
                            url=f"https://www.douyin.com/search/{item.get('word', '')}",
                            discovered_at=datetime.now(timezone.utc).isoformat(),
                        ))
            except Exception as e:
                logger.error("Douyin hot collection failed: %s", e)

        logger.info("Collected %d Douyin hot topics", len(topics))
        return topics
