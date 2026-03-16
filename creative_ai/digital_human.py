# -*- coding: utf-8 -*-
"""数字人视频生成"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import aiohttp

logger = logging.getLogger(__name__)


@dataclass
class DigitalHumanConfig:
    text: str
    voice_id: str = "default"
    avatar_id: str = "default"
    speed: float = 1.0
    output_format: str = "mp4"


class DigitalHumanGenerator:
    """数字人视频生成

    支持对接 HeyGen / D-ID / 自研数字人服务。
    """

    def __init__(self, api_url: str = "http://localhost:8080", api_key: str = "") -> None:
        self.api_url = api_url.rstrip("/")
        self.api_key = api_key

    async def generate(self, config: DigitalHumanConfig) -> Optional[str]:
        """生成数字人视频，返回视频文件路径或URL"""
        payload = {
            "text": config.text,
            "voice_id": config.voice_id,
            "avatar_id": config.avatar_id,
            "speed": config.speed,
            "output_format": config.output_format,
        }
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.api_url}/api/v1/generate",
                    json=payload,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=300),
                ) as resp:
                    data = await resp.json()
                    return data.get("video_url") or data.get("output_path")
        except Exception as e:
            logger.error("Digital human generation failed: %s", e)
            return None

    async def list_avatars(self) -> list[dict]:
        """获取可用的数字人形象列表"""
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    f"{self.api_url}/api/v1/avatars",
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as resp:
                    data = await resp.json()
                    return data.get("avatars", [])
        except Exception as e:
            logger.error("List avatars failed: %s", e)
            return []

    async def list_voices(self) -> list[dict]:
        """获取可用的音色列表"""
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    f"{self.api_url}/api/v1/voices",
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as resp:
                    data = await resp.json()
                    return data.get("voices", [])
        except Exception as e:
            logger.error("List voices failed: %s", e)
            return []

    async def batch_generate(self, texts: list[str], avatar_id: str = "default") -> list[dict]:
        """批量生成数字人视频"""
        results = []
        for i, text in enumerate(texts):
            config = DigitalHumanConfig(text=text, avatar_id=avatar_id)
            output = await self.generate(config)
            results.append({
                "index": i,
                "text": text[:50],
                "output": output,
                "success": output is not None,
            })
            logger.info("Batch %d/%d: %s", i + 1, len(texts), "OK" if output else "FAILED")

        return results
