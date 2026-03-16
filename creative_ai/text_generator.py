# -*- coding: utf-8 -*-
"""文案生成器 - LLM + Prompt工程"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Optional

import aiohttp

logger = logging.getLogger(__name__)


class TextGenerator:
    """广告文案生成"""

    PROMPT_TEMPLATES = {
        "headline": """你是资深信息流广告文案专家。根据以下信息生成广告标题：
产品：{product}
卖点：{selling_points}
目标人群：{audience}
风格：{style}
要求：{constraints}
数量：{count}
只返回JSON数组，格式：[{{"text": "...", "style": "..."}}]""",

        "script": """你是短视频广告脚本编剧。根据以下信息生成口播脚本：
产品：{product}
卖点：{selling_points}
时长：{duration}秒
风格：{style}
要求：前3秒必须有hook，中间讲卖点，结尾有CTA
数量：{count}
只返回JSON数组，格式：[{{"title":"...", "script":"...", "hook":"...", "cta":"..."}}]""",

        "comment": """你是社交媒体运营专家，根据广告内容生成引导评论区话术：
产品：{product}
广告文案：{ad_text}
数量：{count}
只返回JSON数组，格式：[{{"comment":"...", "purpose":"..."}}]""",
    }

    def __init__(
        self,
        api_key: str = "",
        api_base: str = "https://api.openai.com/v1",
        model: str = "gpt-4",
    ) -> None:
        self.api_key = api_key
        self.api_base = api_base
        self.model = model

    async def generate(
        self,
        product: str,
        selling_points: str,
        audience: str = "泛人群",
        style: str = "口语化",
        template_type: str = "headline",
        count: int = 5,
        constraints: str = "15-30字，有吸引力，避免违禁词",
        **kwargs,
    ) -> list[dict]:
        """生成文案"""
        template = self.PROMPT_TEMPLATES.get(template_type, self.PROMPT_TEMPLATES["headline"])
        prompt = template.format(
            product=product,
            selling_points=selling_points,
            audience=audience,
            style=style,
            constraints=constraints,
            count=count,
            **kwargs,
        )

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.api_base}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": "你是广告创意专家，只返回JSON格式。"},
                            {"role": "user", "content": prompt},
                        ],
                        "temperature": 0.8,
                        "max_tokens": 2000,
                    },
                    timeout=aiohttp.ClientTimeout(total=30),
                ) as resp:
                    data = await resp.json()
                    content = data["choices"][0]["message"]["content"]
                    return self._parse_json(content)
        except Exception as e:
            logger.error("Text generation failed: %s", e)
            return []

    @staticmethod
    def _parse_json(text: str) -> list:
        try:
            cleaned = text.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            result = json.loads(cleaned)
            return result if isinstance(result, list) else [result]
        except json.JSONDecodeError:
            logger.warning("Failed to parse LLM output as JSON")
            return []

    async def generate_with_fewshot(
        self,
        product: str,
        selling_points: str,
        examples: list[str],
        count: int = 5,
    ) -> list[dict]:
        """使用Few-shot生成文案"""
        examples_text = "\n".join(f"- {ex}" for ex in examples)
        prompt = f"""根据以下优秀文案的风格和结构，为新产品生成文案。

优秀案例：
{examples_text}

新产品信息：
产品：{product}
卖点：{selling_points}

生成 {count} 条，只返回JSON数组。"""

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.api_base}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={
                        "model": self.model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.7,
                    },
                    timeout=30,
                ) as resp:
                    data = await resp.json()
                    return self._parse_json(data["choices"][0]["message"]["content"])
        except Exception as e:
            logger.error("Few-shot generation failed: %s", e)
            return []
