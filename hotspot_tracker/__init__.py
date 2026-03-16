# -*- coding: utf-8 -*-
"""热点数据模型"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class HotTopic:
    source: str
    title: str
    category: str = ""
    heat_score: float = 0.0
    url: str = ""
    related_keywords: list[str] = field(default_factory=list)
    discovered_at: str = ""
    trending_direction: str = "stable"  # rising / falling / stable
    extra: dict = field(default_factory=dict)
