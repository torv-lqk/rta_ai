# -*- coding: utf-8 -*-
"""微博热搜采集"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

import aiohttp

from hotspot_tracker import HotTopic

logger = logging.getLogger(__name__)

API_URLS = [
    "https://weibo.com/ajax/side/hotSearch",
    "https://api.vvhan.com/api/wbhot",
]


class WeiboCollector:
    async def collect(self, top_n: int = 50) -> list[HotTopic]:
        topics = []
        async with aiohttp.ClientSession() as session:
            for api in API_URLS:
                try:
                    async with session.get(api, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                        data = await resp.json()

                        if "data" in data and "realtime" in data["data"]:
                            for item in data["data"]["realtime"][:top_n]:
                                topics.append(HotTopic(
                                    source="weibo",
                                    title=item.get("word", "").strip(),
                                    category=item.get("category", ""),
                                    heat_score=self._normalize_heat(item.get("num", 0)),
                                    url=f"https://s.weibo.com/weibo?q={item.get('word', '')}",
                                    discovered_at=datetime.now(timezone.utc).isoformat(),
                                ))
                            break
                except Exception as e:
                    logger.debug("Weibo API %s failed: %s", api, e)
                    continue

        logger.info("Collected %d Weibo hot topics", len(topics))
        return topics

    @staticmethod
    def _normalize_heat(num) -> float:
        try:
            return min(100, float(num) / 1_000_000 * 100)
        except (TypeError, ValueError):
            return 0.0
