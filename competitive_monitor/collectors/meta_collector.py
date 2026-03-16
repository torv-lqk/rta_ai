# -*- coding: utf-8 -*-
"""Meta Ad Library 采集器"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

import requests

from competitive_monitor.collectors.base import BaseCollector, CreativeData

logger = logging.getLogger(__name__)


class MetaCollector(BaseCollector):
    """Meta/Facebook 广告素材库采集器

    Meta Ad Library 是完全公开的API，无需登录。
    返回的数据包含素材、投放地区、活跃状态及 spend/impressions 区间值。
    """

    BASE_URL = "https://www.facebook.com/ads/library/api"
    RATE_LIMIT_DELAY = 2.0  # 秒

    def __init__(self, access_token: str = "") -> None:
        super().__init__()
        self.access_token = access_token

    def fetch_ads(
        self,
        advertiser_id: str,
        region: str = "US",
        active_status: str = "ACTIVE",
        limit: int = 200,
    ) -> list[CreativeData]:
        """采集指定广告主的广告素材

        Args:
            advertiser_id: 竞品的 Facebook Page ID
            region: 投放地区代码
            active_status: ACTIVE / ALL
            limit: 单次请求数量上限
        """
        params = {
            "ad_type": "ALL",
            "ad_reached_countries": [region],
            "active_status": active_status,
            "by_ids": True,
            "ids": [advertiser_id],
            "limit": limit,
            "fields": ",".join([
                "ad_snapshot_url",
                "creative_bodies",
                "creative_link_captions",
                "creative_link_titles",
                "creative_link_descriptions",
                "duration",
                "currency",
                "spend",
                "impressions",
                "start_date",
                "end_date",
                "languages",
                "page_name",
                "page_id",
            ]),
        }

        if self.access_token:
            params["access_token"] = self.access_token

        try:
            resp = requests.get(self.BASE_URL, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as e:
            logger.error("Meta API request failed for advertiser %s: %s", advertiser_id, e)
            return []

        ads = data.get("data", [])
        results = []
        for ad in ads:
            result = CreativeData(
                source="meta",
                ad_id=ad.get("id", ""),
                title=self._extract_title(ad),
                text=self._extract_text(ad),
                image_urls=self._extract_images(ad),
                video_urls=self._extract_videos(ad),
                landing_page_url=self._extract_landing_page(ad),
                start_date=self._parse_date(ad.get("start_date")),
                end_date=self._parse_date(ad.get("end_date")),
                spend_lower=self._parse_spend(ad, "lower_bound"),
                spend_upper=self._parse_spend(ad, "upper_bound"),
                impressions_lower=self._parse_impressions(ad, "lower_bound"),
                impressions_upper=self._parse_impressions(ad, "upper_bound"),
                currency=ad.get("currency", "USD"),
                languages=ad.get("languages", []),
                page_name=ad.get("page_name", ""),
                page_id=ad.get("page_id", ""),
                captured_at=datetime.now(timezone.utc).isoformat(),
                extra={"snapshot_url": ad.get("ad_snapshot_url", "")},
            )
            results.append(result)

        logger.info("Fetched %d ads from Meta for advertiser %s", len(results), advertiser_id)
        return results

    def _extract_title(self, ad: dict) -> str:
        titles = ad.get("creative_link_titles", [])
        return titles[0] if titles else ""

    def _extract_text(self, ad: dict) -> str:
        bodies = ad.get("creative_bodies", [])
        captions = ad.get("creative_link_captions", [])
        parts = []
        if bodies:
            parts.extend(bodies)
        if captions:
            parts.extend(captions)
        return " | ".join(parts)

    def _extract_images(self, ad: dict) -> list[str]:
        images = []
        snapshot_url = ad.get("ad_snapshot_url", "")
        if snapshot_url:
            images.append(snapshot_url)
        return images

    def _extract_videos(self, ad: dict) -> list[str]:
        return []

    def _extract_landing_page(self, ad: dict) -> str:
        descriptions = ad.get("creative_link_descriptions", [])
        return descriptions[0] if descriptions else ""

    def _parse_date(self, date_str: Optional[str]) -> Optional[str]:
        if not date_str:
            return None
        try:
            dt = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
            return dt.isoformat()
        except (ValueError, AttributeError):
            return date_str

    def _parse_spend(self, ad: dict, bound: str) -> Optional[float]:
        spend = ad.get("spend", {})
        val = spend.get(bound)
        return float(val) if val is not None else None

    def _parse_impressions(self, ad: dict, bound: str) -> Optional[int]:
        impressions = ad.get("impressions", {})
        val = impressions.get(bound)
        return int(val) if val is not None else None

    async def collect(self, advertiser_ids: list[str], **kwargs) -> list[CreativeData]:
        """异步采集接口"""
        all_ads = []
        for aid in advertiser_ids:
            try:
                ads = self.fetch_ads(
                    advertiser_id=aid,
                    region=kwargs.get("region", "US"),
                    active_status=kwargs.get("active_status", "ACTIVE"),
                )
                all_ads.extend(ads)
                await self._delay(self.RATE_LIMIT_DELAY)
            except Exception as e:
                logger.error("Failed to collect Meta ads for %s: %s", aid, e)
        return all_ads
