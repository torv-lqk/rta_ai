# -*- coding: utf-8 -*-
"""热点→创意方向转化引擎"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

import aiohttp

from hotspot_tracker import HotTopic

logger = logging.getLogger(__name__)


class CreativeMatcher:
    """用LLM将热点转化为可执行的创意方向"""

    def __init__(
        self,
        llm_api_key: str = "",
        llm_api_base: str = "https://api.openai.com/v1",
        llm_model: str = "gpt-4",
        brand_context: str = "",
    ) -> None:
        self.api_key = llm_api_key
        self.api_base = llm_api_base
        self.model = llm_model
        self.brand_context = brand_context or "请在此填写品牌和产品信息"

    async def generate_angles(self, hotspot: HotTopic, historical_examples: str = "") -> list[dict]:
        """为热点生成创意方向"""
        prompt = f"""你是一个资深广告创意总监，擅长将社会热点转化为广告创意。

## 品牌/产品信息
{self.brand_context}

## 当前热点
标题：{hotspot.title}
平台：{hotspot.source}
热度：{hotspot.heat_score}/100
趋势：{hotspot.trending_direction}
相关关键词：{', '.join(hotspot.related_keywords)}

## 历史相关素材参考
{historical_examples or '暂无'}

## 任务
请生成 5 个创意方向，每个包含：
1. angle: 创意角度（一句话描述）
2. target_audience: 目标人群
3. format: 素材形式建议（短视频/图文/直播等）
4. hook: 前3秒怎么抓人
5. risk: 风险评估（低/中/高，说明原因）
6. match_score: 预估匹配度（0-100）

注意：
- 结合点要自然，不要硬蹭热点
- 评估品牌安全风险
- 如果热点不适合本品牌，返回空数组并说明原因

请以JSON数组格式返回，不要其他内容。"""

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.api_base}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={
                        "model": self.model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.7,
                        "max_tokens": 2000,
                    },
                    timeout=aiohttp.ClientTimeout(total=30),
                ) as resp:
                    data = await resp.json()
                    content = data["choices"][0]["message"]["content"]
                    angles = json.loads(content)
                    if isinstance(angles, dict) and "angles" in angles:
                        angles = angles["angles"]
                    return angles[:5] if isinstance(angles, list) else []
        except Exception as e:
            logger.error("LLM creative matching failed: %s", e)
            return []

    async def batch_process(
        self,
        hotspots: list[HotTopic],
        heat_threshold: float = 60.0,
        historical_examples: str = "",
    ) -> list[dict]:
        """批量处理，只处理高热度热点"""
        eligible = [h for h in hotspots if h.heat_score > heat_threshold]

        results = []
        for hotspot in eligible:
            angles = await self.generate_angles(hotspot, historical_examples)
            if angles:
                best = max(angles, key=lambda a: a.get("match_score", 0))
                if best.get("match_score", 0) >= 50:
                    results.append({
                        "hotspot": hotspot.__dict__,
                        "creative_angles": angles,
                        "best_angle": best,
                        "generated_at": datetime.now(timezone.utc).isoformat(),
                    })

        return results
