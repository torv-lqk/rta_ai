# -*- coding: utf-8 -*-
"""图片生成器 - SD/Midjourney API"""
from __future__ import annotations

import base64
import io
import json
import logging
from typing import Optional

import aiohttp

logger = logging.getLogger(__name__)


class ImageGenerator:
    """广告图片生成"""

    def __init__(
        self,
        sd_api_url: str = "http://localhost:7860/sdapi/v1",
        sd_checkpoint: str = "",
    ) -> None:
        self.sd_api_url = sd_api_url.rstrip("/")
        self.sd_checkpoint = sd_checkpoint

    async def txt2img(
        self,
        prompt: str,
        negative_prompt: str = "low quality, blurry, watermark, text",
        width: int = 512,
        height: int = 512,
        steps: int = 30,
        cfg_scale: float = 7.5,
        seed: int = -1,
    ) -> Optional[bytes]:
        """文生图（Stable Diffusion）"""
        payload = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": width,
            "height": height,
            "steps": steps,
            "cfg_scale": cfg_scale,
            "seed": seed,
            "batch_size": 1,
        }
        if self.sd_checkpoint:
            payload["override_settings"] = {"sd_model_checkpoint": self.sd_checkpoint}

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.sd_api_url}/txt2img",
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=120),
                ) as resp:
                    data = await resp.json()
                    images = data.get("images", [])
                    if images:
                        return base64.b64decode(images[0])
        except Exception as e:
            logger.error("txt2img failed: %s", e)
        return None

    async def img2img(
        self,
        init_image: bytes,
        prompt: str,
        denoising_strength: float = 0.5,
        **kwargs,
    ) -> Optional[bytes]:
        """图生图"""
        b64_image = base64.b64encode(init_image).decode()
        payload = {
            "init_images": [b64_image],
            "prompt": prompt,
            "denoising_strength": denoising_strength,
            **kwargs,
        }

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.sd_api_url}/img2img",
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=120),
                ) as resp:
                    data = await resp.json()
                    images = data.get("images", [])
                    if images:
                        return base64.b64decode(images[0])
        except Exception as e:
            logger.error("img2img failed: %s", e)
        return None

    async def generate_ad_poster(
        self,
        product_desc: str,
        style: str = "commercial photography",
        text_overlay: str = "",
        size: str = "1080x1920",
    ) -> Optional[bytes]:
        """生成广告海报（基础版：生成底图，文字后续合成）"""
        w, h = map(int, size.split("x"))
        prompt = (
            f"Professional advertisement poster for {product_desc}, "
            f"{style}, high quality, 8k, studio lighting, clean background"
        )

        return await self.txt2img(
            prompt=prompt,
            width=w,
            height=h,
        )
