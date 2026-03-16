# -*- coding: utf-8 -*-
"""App Store / Google Play 排名监控"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

import aiohttp

from competitive_monitor.collectors.base import BaseCollector, CreativeData

logger = logging.getLogger(__name__)


class AppStoreMonitor(BaseCollector):
    """App Store 排名与下载量监控

    可对接七麦/点点数据等第三方API。
    这里提供基础框架，默认使用公开可访问的数据源。
    """

    def __init__(self, api_key: str = "", api_url: str = "") -> None:
        super().__init__()
        self.api_key = api_key
        self.api_url = api_url

    async def collect(
        self,
        app_ids: list[str] | None = None,
        bundle_ids: list[str] | None = None,
        countries: list[str] | None = None,
        **kwargs,
    ) -> list[CreativeData]:
        """采集App Store数据

        Args:
            app_ids: App Store应用ID列表
            bundle_ids: Bundle ID列表
            countries: 国家/地区代码列表
        """
        all_data = []
        targets = app_ids or bundle_ids or []

        for target in targets:
            try:
                data = await self._fetch_app_info(target, countries or ["CN"])
                if data:
                    all_data.append(data)
                await asyncio.sleep(1)
            except Exception as e:
                logger.error("Failed to fetch app info for %s: %s", target, e)

        logger.info("Collected App Store data for %d apps", len(all_data))
        return all_data

    async def _fetch_app_info(self, app_id: str, countries: list[str]) -> Optional[CreativeData]:
        """获取单个App的信息"""
        # 方案1: 使用iTunes Search API（公开免费）
        url = f"https://itunes.apple.com/lookup?id={app_id}&country={countries[0]}"

        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                    data = await resp.json()
                    results = data.get("results", [])
                    if not results:
                        return None

                    app = results[0]
                    return CreativeData(
                        source="appstore",
                        ad_id=app.get("trackId", ""),
                        title=app.get("trackName", ""),
                        text=app.get("description", "")[:500],
                        image_urls=[app.get("artworkUrl512", "")],
                        landing_page_url=app.get("trackViewUrl", ""),
                        page_name=app.get("sellerName", ""),
                        captured_at=datetime.now(timezone.utc).isoformat(),
                        extra={
                            "bundle_id": app.get("bundleId", ""),
                            "price": app.get("price", 0),
                            "average_rating": app.get("averageUserRating", 0),
                            "rating_count": app.get("userRatingCount", 0),
                            "current_version": app.get("version", ""),
                            "category": app.get("primaryGenreName", ""),
                            "release_date": app.get("releaseDate", ""),
                        },
                    )
        except Exception as e:
            logger.error("iTunes API error for app %s: %s", app_id, e)
            return None

    async def get_rank_history(self, app_id: str, country: str = "CN") -> dict:
        """获取排名历史（需要第三方API支持）"""
        if not self.api_url or not self.api_key:
            logger.warning("No third-party API configured for rank history")
            return {}

        url = f"{self.api_url}/app/{app_id}/rank"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        params = {"country": country}

        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, headers=headers, params=params, timeout=10) as resp:
                    return await resp.json()
        except Exception as e:
            logger.error("Rank history fetch failed: %s", e)
            return {}
