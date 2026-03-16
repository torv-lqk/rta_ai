# -*- coding: utf-8 -*-
"""竞品监控调度器"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional

from competitive_monitor.collectors.base import CreativeData
from competitive_monitor.collectors.meta_collector import MetaCollector
from competitive_monitor.collectors.douyin_collector import DouyinCollector
from competitive_monitor.collectors.appstore_monitor import AppStoreMonitor
from competitive_monitor.collectors.third_party_collector import ThirdPartyCollector
from competitive_monitor.dedup.clustering import CreativeClusterer
from competitive_monitor.insight.pattern_miner import PatternMiner
from competitive_monitor.insight.report_generator import ReportGenerator
from competitive_monitor.analyzer.visual_analyzer import VisualAnalyzer
from competitive_monitor.analyzer.text_analyzer import TextAnalyzer
from competitive_monitor.analyzer.structure_analyzer import StructureAnalyzer
from config.settings import get_settings

logger = logging.getLogger(__name__)


class CompetitiveMonitorScheduler:
    """竞品素材监控调度中心"""

    def __init__(self) -> None:
        settings = get_settings()
        self.meta_collector = MetaCollector(access_token=settings.meta_access_token)
        self.douyin_collector = DouyinCollector(
            cookies=settings.douyin_cookie_list,
            headless=settings.douyin_headless,
        )
        self.appstore_monitor = AppStoreMonitor()
        self.third_party = ThirdPartyCollector(
            api_key=settings.appgrowing_api_key,
            api_url=settings.appgrowing_api_url,
        ) if settings.appgrowing_api_key else None
        self.clusterer = CreativeClusterer()
        self.pattern_miner = PatternMiner()
        self.report_generator = ReportGenerator()
        self.visual_analyzer = VisualAnalyzer(
            clip_model_name=settings.clip_model,
            yolo_model_name=settings.yolo_model,
        )
        self.text_analyzer = TextAnalyzer()
        self.structure_analyzer = StructureAnalyzer()

        self._storage = None

    async def run_daily_scan(
        self,
        meta_advertiser_ids: list[str] | None = None,
        douyin_keywords: list[str] | None = None,
        app_ids: list[str] | None = None,
    ) -> dict:
        """执行每日全量扫描"""
        logger.info("Starting daily competitive scan...")
        all_creatives: list[CreativeData] = []

        # 并发采集各平台
        tasks = []
        if meta_advertiser_ids:
            tasks.append(self.meta_collector.collect(advertiser_ids=meta_advertiser_ids))
        if douyin_keywords:
            tasks.append(self.douyin_collector.collect(keywords=douyin_keywords))
        if app_ids:
            tasks.append(self.appstore_monitor.collect(app_ids=app_ids))

        results = await asyncio.gather(*tasks, return_exceptions=True)
        for r in results:
            if isinstance(r, list):
                all_creatives.extend(r)
            elif isinstance(r, Exception):
                logger.error("Collection task failed: %s", r)

        # 第三方平台（串行，避免API限流）
        if self.third_party:
            try:
                tp_results = await self.third_party.collect()
                all_creatives.extend(tp_results)
            except Exception as e:
                logger.error("Third-party collection failed: %s", e)

        logger.info("Total collected: %d creatives", len(all_creatives))

        # 聚类去重
        groups = self.clusterer.cluster(all_creatives)

        # 规律挖掘
        patterns = self.pattern_miner.mine(groups)

        # 生成报告
        trending = [c for g in groups.values() for c in g if (c.duration_days or 0) >= 7]
        report = self.report_generator.generate_daily_report(
            new_creatives=all_creatives[:50],
            trending_creatives=trending[:50],
            patterns=patterns.recommendations,
        )

        return {
            "total_creatives": len(all_creatives),
            "cluster_count": len(groups),
            "trending_count": len(trending),
            "patterns": patterns.recommendations,
            "report": report,
            "scanned_at": datetime.now(timezone.utc).isoformat(),
        }
