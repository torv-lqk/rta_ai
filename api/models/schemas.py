# -*- coding: utf-8 -*-
"""Pydantic数据模型"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class CreativeIn(BaseModel):
    source: str = ""
    title: str = ""
    text: str = ""
    image_url: Optional[str] = None
    video_url: Optional[str] = None
    competitor: str = ""


class CreativeOut(BaseModel):
    ad_id: str
    source: str
    title: str
    text: str = ""
    activity_score: float = 0.0
    duration_days: Optional[int] = None


class ClusterOut(BaseModel):
    cluster_id: int
    size: int
    representative: CreativeOut


class MonitorRequest(BaseModel):
    meta_advertiser_ids: list[str] = []
    douyin_keywords: list[str] = []
    app_ids: list[str] = []


class MonitorResponse(BaseModel):
    total_creatives: int = 0
    cluster_count: int = 0
    trending_count: int = 0
    patterns: list[str] = []
    scanned_at: str = ""


class HotTopicOut(BaseModel):
    source: str
    title: str
    category: str = ""
    heat_score: float = 0.0
    url: str = ""
    trending_direction: str = "stable"


class HotspotResponse(BaseModel):
    total: int = 0
    topics: list[HotTopicOut] = []


class TextGenRequest(BaseModel):
    product: str
    selling_points: str
    audience: str = "泛人群"
    style: str = "口语化"
    template_type: str = "headline"
    count: int = 5


class ImageGenRequest(BaseModel):
    prompt: str
    negative_prompt: str = "low quality, blurry, watermark"
    width: int = 512
    height: int = 512


class PredictionRequest(BaseModel):
    image_path: Optional[str] = None
    text: str = ""
    duration: float = 0
    has_face: bool = False
    has_subtitle: bool = False
    has_product: bool = False
    has_cta: bool = False
    audience: str = "all"
    position: str = "feed"


class PredictionOut(BaseModel):
    ctr: float = 0.0
    cvr: float = 0.0
    completion_rate: float = 0.0
    composite_score: float = 0.0


class HealthOut(BaseModel):
    status: str = "ok"
    version: str = "0.1.0"
