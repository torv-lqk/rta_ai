# -*- coding: utf-8 -*-
"""素材生成API"""
from __future__ import annotations

import base64
import logging

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from api.models.schemas import TextGenRequest, ImageGenRequest

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/creative", tags=["素材生成"])


@router.post("/text/generate")
async def generate_text(req: TextGenRequest):
    """文案生成"""
    try:
        from creative_ai.text_generator import TextGenerator
        from config.settings import get_settings
        settings = get_settings()
        gen = TextGenerator(
            api_key=settings.llm_api_key,
            api_base=settings.llm_api_base,
            model=settings.llm_model,
        )
        results = await gen.generate(
            product=req.product,
            selling_points=req.selling_points,
            audience=req.audience,
            style=req.style,
            template_type=req.template_type,
            count=req.count,
        )
        return {"results": results}
    except Exception as e:
        logger.error("Text gen failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/image/generate")
async def generate_image(req: ImageGenRequest):
    """图片生成"""
    try:
        from creative_ai.image_generator import ImageGenerator
        from config.settings import get_settings
        settings = get_settings()
        gen = ImageGenerator(sd_api_url=settings.sd_api_url)
        img_bytes = await gen.txt2img(
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            width=req.width,
            height=req.height,
        )
        if img_bytes:
            return Response(content=img_bytes, media_type="image/png")
        raise HTTPException(status_code=500, detail="Image generation returned empty")
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Image gen failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
