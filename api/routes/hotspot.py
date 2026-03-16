# -*- coding: utf-8 -*-
"""热点API"""
from __future__ import annotations

import logging

from fastapi import APIRouter, Query

from api.models.schemas import HotTopicOut, HotspotResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/hotspot", tags=["热点趋势"])


@router.get("/latest", response_model=HotspotResponse)
async def get_hotspots(top_n: int = Query(default=50, ge=1, le=200)):
    """获取最新热点"""
    try:
        from hotspot_tracker.aggregator import HotspotAggregator
        agg = HotspotAggregator()
        topics = await agg.collect_all()
        result = topics[:top_n]
        return HotspotResponse(
            total=len(topics),
            topics=[HotTopicOut(
                source=t.source, title=t.title, category=t.category,
                heat_score=t.heat_score, url=t.url, trending_direction=t.trending_direction,
            ) for t in result],
        )
    except Exception as e:
        logger.error("Hotspot fetch failed: %s", e)
        return HotspotResponse(total=0, topics=[])


@router.get("/creative-angles", response_model=list[dict])
async def get_creative_angles(
    title: str = Query(..., description="热点标题"),
    source: str = Query(default="weibo"),
):
    """获取热点的创意方向建议"""
    try:
        from hotspot_tracker import HotTopic
        from hotspot_tracker.creative_matcher import CreativeMatcher
        from config.settings import get_settings

        settings = get_settings()
        matcher = CreativeMatcher(
            llm_api_key=settings.llm_api_key,
            llm_api_base=settings.llm_api_base,
            llm_model=settings.llm_model,
        )
        topic = HotTopic(source=source, title=title, heat_score=80)
        angles = await matcher.generate_angles(topic)
        return angles
    except Exception as e:
        logger.error("Creative angles failed: %s", e)
        return []
