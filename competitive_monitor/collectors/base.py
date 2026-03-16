# -*- coding: utf-8 -*-
"""采集器基类"""
from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class CreativeData:
    """素材数据统一格式"""
    source: str                              # 来源平台: meta/douyin/kuaishou/xiaohongshu
    ad_id: str                               # 广告ID
    title: str = ""                          # 标题
    text: str = ""                           # 文案内容
    image_urls: list[str] = field(default_factory=list)
    video_urls: list[str] = field(default_factory=list)
    landing_page_url: str = ""
    start_date: Optional[str] = None         # 开始投放日期
    end_date: Optional[str] = None           # 最后出现日期（停投则为最后活跃日期）
    spend_lower: Optional[float] = None      # 消耗区间下限（估算）
    spend_upper: Optional[float] = None      # 消耗区间上限（估算）
    impressions_lower: Optional[int] = None
    impressions_upper: Optional[int] = None
    currency: str = "CNY"
    languages: list[str] = field(default_factory=list)
    page_name: str = ""
    page_id: str = ""
    competitor: str = ""                     # 竞品名称（手动标记）
    captured_at: str = ""                    # 采集时间
    extra: dict = field(default_factory=dict)  # 平台特有字段

    @property
    def duration_days(self) -> Optional[int]:
        """投放持续天数"""
        if not self.start_date:
            return None
        try:
            start = __import__("datetime").datetime.fromisoformat(self.start_date.replace("Z", "+00:00"))
            end = start
            if self.end_date:
                end = __import__("datetime").datetime.fromisoformat(self.end_date.replace("Z", "+00:00"))
            return max(1, (end - start).days)
        except (ValueError, TypeError):
            return None

    @property
    def activity_score(self) -> float:
        """活跃度评分（代理指标：投放时长越长分越高）"""
        days = self.duration_days or 1
        spend_mid = ((self.spend_lower or 0) + (self.spend_upper or 0)) / 2
        return days * 2 + spend_mid / 1000


class BaseCollector(ABC):
    """采集器基类"""

    def __init__(self) -> None:
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

    @abstractmethod
    async def collect(self, **kwargs) -> list[CreativeData]:
        """采集素材数据"""
        ...

    @staticmethod
    async def _delay(seconds: float) -> None:
        """异步延迟"""
        await asyncio.sleep(seconds)
