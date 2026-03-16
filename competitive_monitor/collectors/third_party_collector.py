# -*- coding: utf-8 -*-
"""第三方平台采集器 - AppGrowing / 广大大等"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional

import aiohttp

from competitive_monitor.collectors.base import BaseCollector, CreativeData

logger = logging.getLogger(__name__)


class ThirdPartyCollector(BaseCollector):
    """第三方广告监控平台API采集

    支持 AppGrowing、广大大、SocialPeta 等平台。
    需要购买对应平台的API服务。
    """

    def __init__(self, api_key: str, api_url: str = "") -> None:
        super().__init__()
        self.api_key = api_key
        self.api_url = api_url

    async def collect(
        self,
        keywords: list[str] | None = None,
        competitors: list[str] | None = None,
        platforms: list[str] | None = None,
        **kwargs,
    ) -> list[CreativeData]:
        """采集素材数据

        Args:
            keywords: 搜索关键词
            competitors: 竞品名称/ID列表
            platforms: 目标平台过滤
        """
        if not self.api_url:
            logger.warning("No third-party API URL configured")
            return []

        all_creatives = []
        page = 1
        max_pages = kwargs.get("max_pages", 10)

        while page <= max_pages:
            try:
                data = await self._fetch_page(
                    keywords=keywords or [],
                    competitors=competitors or [],
                    platforms=platforms or [],
                    page=page,
                    page_size=50,
                )
                items = data.get("items", [])
                if not items:
                    break

                for item in items:
                    creative = self._parse_item(item)
                    if creative:
                        all_creatives.append(creative)

                if len(items) < 50:
                    break
                page += 1
                await asyncio.sleep(1)
            except Exception as e:
                logger.error("Third-party API page %d failed: %s", page, e)
                break

        logger.info("Collected %d creatives from third-party API", len(all_creatives))
        return all_creatives

    async def _fetch_page(
        self,
        keywords: list[str],
        competitors: list[str],
        platforms: list[str],
        page: int,
        page_size: int,
    ) -> dict:
        """请求第三方API"""
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "keywords": keywords,
            "advertisers": competitors,
            "platforms": platforms,
            "page": page,
            "page_size": page_size,
        }

        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.api_url}/v1/ads/search",
                headers=headers,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as resp:
                resp.raise_for_status()
                return await resp.json()

    def _parse_item(self, item: dict) -> Optional[CreativeData]:
        """解析第三方平台返回的数据"""
        try:
            return CreativeData(
                source=item.get("platform", "third_party"),
                ad_id=item.get("ad_id", ""),
                title=item.get("title", ""),
                text=item.get("text", ""),
                image_urls=item.get("image_urls", []),
                video_urls=item.get("video_urls", []),
                landing_page_url=item.get("landing_url", ""),
                start_date=item.get("first_seen"),
                end_date=item.get("last_seen"),
                competitor=item.get("advertiser_name", ""),
                captured_at=datetime.now(timezone.utc).isoformat(),
                extra={
                    "category": item.get("category", ""),
                    "estimated_impressions": item.get("est_impressions"),
                    "creative_type": item.get("creative_type", ""),
                    "tags": item.get("tags", []),
                },
            )
        except Exception as e:
            logger.debug("Failed to parse item: %s", e)
            return None
