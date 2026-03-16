# -*- coding: utf-8 -*-
"""效果预估API"""
from __future__ import annotations

import logging

import numpy as np
from fastapi import APIRouter, HTTPException

from api.models.schemas import PredictionRequest, PredictionOut

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/prediction", tags=["效果预估"])


@router.post("/predict", response_model=PredictionOut)
async def predict(req: PredictionRequest):
    """预估素材效果（CTR/CVR/完播率）"""
    try:
        from prediction.feature_extractor import FeatureExtractor
        from config.settings import get_settings
        settings = get_settings()

        extractor = FeatureExtractor()
        features = extractor.extract_structured({
            "duration": req.duration,
            "has_face": int(req.has_face),
            "has_subtitle": int(req.has_subtitle),
            "has_product": int(req.has_product),
            "has_cta": int(req.has_cta),
            "text_length": len(req.text),
        })
        context = extractor.extract_context(req.audience, req.position, "noon")

        # 用简化特征（无CLIP/BERT时也能运行）
        import torch
        x = torch.FloatTensor(np.concatenate([features, context])).unsqueeze(0)

        # 尝试加载模型，失败则用规则预估
        try:
            from prediction.model import MMoEPredictor
            model = MMoEPredictor.load(settings.prediction_model_path, input_dim=x.shape[1])
            preds = model.predict(x)
        except Exception:
            # 规则兜底
            preds = {
                "ctr": 0.02 + len(req.text) * 0.0001,
                "cvr": 0.005 + int(req.has_cta) * 0.01,
                "completion_rate": max(0.3, 1.0 - req.duration / 60.0),
            }

        composite = preds["ctr"] * 0.4 + preds["cvr"] * 0.4 + preds["completion_rate"] * 0.2
        return PredictionOut(
            ctr=round(preds["ctr"], 4),
            cvr=round(preds["cvr"], 4),
            completion_rate=round(preds["completion_rate"], 4),
            composite_score=round(composite, 4),
        )
    except Exception as e:
        logger.error("Prediction failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
