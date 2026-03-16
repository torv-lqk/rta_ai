# -*- coding: utf-8 -*-
"""竞品监控API"""
from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, HTTPException

from api.models.schemas import MonitorRequest, MonitorResponse, ClusterOut

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/competitive", tags=["竞品监控"])


@router.post("/scan", response_model=MonitorResponse)
async def run_scan(req: MonitorRequest):
    """执行竞品素材扫描"""
    try:
        from competitive_monitor.scheduler import CompetitiveMonitorScheduler
        scheduler = CompetitiveMonitorScheduler()
        result = await scheduler.run_daily_scan(
            meta_advertiser_ids=req.meta_advertiser_ids or None,
            douyin_keywords=req.douyin_keywords or None,
            app_ids=req.app_ids or None,
        )
        return MonitorResponse(**result)
    except Exception as e:
        logger.error("Scan failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
