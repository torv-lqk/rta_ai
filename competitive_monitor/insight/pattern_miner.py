# -*- coding: utf-8 -*-
"""规律挖掘 - 从素材数据中发现高效果素材的共同特征"""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from competitive_monitor.collectors.base import CreativeData

logger = logging.getLogger(__name__)


@dataclass
class PatternResult:
    common_visual_tags: dict[str, float] = field(default_factory=dict)
    common_textual_tags: dict[str, float] = field(default_factory=dict)
    common_structural_tags: dict[str, float] = field(default_factory=dict)
    top_creatives: list[dict] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)


class PatternMiner:
    """规律挖掘引擎"""

    def __init__(self, min_frequency: float = 0.3) -> None:
        self.min_frequency = min_frequency

    def mine(self, creative_groups: dict[int, list[CreativeData]], tags_map: dict[str, dict] | None = None) -> PatternResult:
        """从聚类后的素材组中挖掘规律

        Args:
            creative_groups: {cluster_id: [CreativeData, ...]}
            tags_map: {ad_id: {"visual": [...], "textual": [...], "structural": [...]}}
        """
        # 计算每组活跃度
        scored_groups = []
        for group_id, variants in creative_groups.items():
            latest = max(variants, key=lambda v: v.start_date or "")
            activity = latest.activity_score
            scored_groups.append({
                "group_id": group_id,
                "representative": latest,
                "variant_count": len(variants),
                "activity_score": activity,
            })

        scored_groups.sort(key=lambda x: x["activity_score"], reverse=True)

        if tags_map:
            patterns = self._find_patterns(scored_groups[:50], tags_map)
        else:
            patterns = self._find_patterns_basic(scored_groups[:50])

        patterns.top_creatives = scored_groups[:20]
        patterns.recommendations = self._generate_recommendations(patterns)

        return patterns

    def _find_patterns(self, groups: list[dict], tags_map: dict[str, dict]) -> PatternResult:
        """基于标签的特征发现"""
        result = PatternResult()
        n = len(groups)
        if n == 0:
            return result

        visual_counter: Counter = Counter()
        textual_counter: Counter = Counter()
        structural_counter: Counter = Counter()

        for g in groups:
            ad_id = g["representative"].ad_id
            tags = tags_map.get(ad_id, {})

            for tag in tags.get("visual", []):
                visual_counter[tag] += 1 + g["variant_count"] * 0.3
            for tag in tags.get("textual", []):
                textual_counter[tag] += 1 + g["variant_count"] * 0.3
            for tag in tags.get("structural", []):
                structural_counter[tag] += 1 + g["variant_count"] * 0.3

        # 归一化并过滤低频特征
        for counter, attr in [
            (visual_counter, "common_visual_tags"),
            (textual_counter, "common_textual_tags"),
            (structural_counter, "common_structural_tags"),
        ]:
            total = sum(counter.values())
            filtered = {k: round(v / total, 2) for k, v in counter.items() if v / total >= self.min_frequency}
            setattr(result, attr, dict(sorted(filtered.items(), key=lambda x: -x[1])))

        return result

    def _find_patterns_basic(self, groups: list[dict]) -> PatternResult:
        """基于基础数据特征的模式发现（无需标签）"""
        result = PatternResult()
        n = len(groups)
        if n == 0:
            return result

        # 分析时长分布
        durations = [g["representative"].duration_days or 1 for g in groups]
        avg_duration = sum(durations) / len(durations)
        long_running = sum(1 for d in durations if d >= 7)

        # 分析变体数量
        multi_variant = sum(1 for g in groups if g["variant_count"] >= 3)

        result.recommendations = [
            f"高活跃素材平均投放 {avg_duration:.0f} 天，其中 {long_running}/{n} 条投放超过7天",
            f"{multi_variant}/{n} 条高活跃素材有3个以上变体版本",
        ]

        return result

    @staticmethod
    def _generate_recommendations(patterns: PatternResult) -> list[str]:
        """基于发现的规律生成建议"""
        recs = []

        if patterns.common_visual_tags:
            top_visual = list(patterns.common_visual_tags.items())[:3]
            tags_str = "、".join(f"{k}({v:.0%})" for k, v in top_visual)
            recs.append(f"高效果素材的视觉特征：{tags_str}")

        if patterns.common_textual_tags:
            top_text = list(patterns.common_textual_tags.items())[:3]
            tags_str = "、".join(f"{k}({v:.0%})" for k, v in top_text)
            recs.append(f"高效果素材的文案特征：{tags_str}")

        if patterns.common_structural_tags:
            top_struct = list(patterns.common_structural_tags.items())[:3]
            tags_str = "、".join(f"{k}({v:.0%})" for k, v in top_struct)
            recs.append(f"高效果素材的结构特征：{tags_str}")

        return recs
