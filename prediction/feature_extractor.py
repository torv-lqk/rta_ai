# -*- coding: utf-8 -*-
"""多模态特征工程"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class CreativeFeatures:
    """素材特征"""
    visual_embedding: np.ndarray | None = None   # CLIP visual (512/768-d)
    text_embedding: np.ndarray | None = None     # BERT text (768-d)
    structured_features: np.ndarray | None = None  # 手工特征
    context_features: np.ndarray | None = None    # 上下文特征（人群/版位/时段）

    def to_tensor(self) -> np.ndarray:
        """拼接为统一特征向量"""
        parts = []
        if self.visual_embedding is not None:
            parts.append(self.visual_embedding)
        if self.text_embedding is not None:
            parts.append(self.text_embedding)
        if self.structured_features is not None:
            parts.append(self.structured_features)
        if self.context_features is not None:
            parts.append(self.context_features)
        if not parts:
            raise ValueError("No features available")
        return np.concatenate(parts)


class FeatureExtractor:
    """多模态特征提取器"""

    STRUCTURED_FEATURE_DIM = 32

    def __init__(
        self,
        clip_model: str = "ViT-L/14",
        bert_model: str = "bert-base-chinese",
    ) -> None:
        self.clip_model_name = clip_model
        self.bert_model_name = bert_model
        self._clip_model = None
        self._clip_processor = None
        self._bert_tokenizer = None
        self._bert_model = None

    def _init_clip(self):
        if self._clip_model is None:
            from transformers import CLIPModel, CLIPProcessor
            import torch
            logger.info("Loading CLIP: %s", self.clip_model_name)
            self._clip_model = CLIPModel.from_pretrained(self.clip_model_name)
            self._clip_processor = CLIPProcessor.from_pretrained(self.clip_model_name)
            self._clip_model.eval()

    def _init_bert(self):
        if self._bert_model is None:
            from transformers import AutoModel, AutoTokenizer
            import torch
            logger.info("Loading BERT: %s", self.bert_model_name)
            self._bert_tokenizer = AutoTokenizer.from_pretrained(self.bert_model_name)
            self._bert_model = AutoModel.from_pretrained(self.bert_model_name)
            self._bert_model.eval()

    def extract_visual(self, image_path: str) -> np.ndarray:
        """提取视觉特征"""
        import torch
        from PIL import Image
        import cv2

        self._init_clip()
        img = Image.open(image_path).convert("RGB")

        inputs = self._clip_processor(images=img, return_tensors="pt")
        with torch.no_grad():
            features = self._clip_model.get_image_features(**inputs)
            return features.cpu().numpy().flatten()

    def extract_visual_from_frame(self, frame: np.ndarray) -> np.ndarray:
        """从numpy帧提取视觉特征"""
        import torch
        from PIL import Image

        self._init_clip()
        rgb = Image.fromarray(frame)
        inputs = self._clip_processor(images=rgb, return_tensors="pt")
        with torch.no_grad():
            features = self._clip_model.get_image_features(**inputs)
            return features.cpu().numpy().flatten()

    def extract_text(self, text: str) -> np.ndarray:
        """提取文本特征"""
        import torch

        self._init_bert()
        inputs = self._bert_tokenizer(text, max_length=128, truncation=True, return_tensors="pt")
        with torch.no_grad():
            outputs = self._bert_model(**inputs)
            cls_embedding = outputs.last_hidden_state[:, 0, :]
            return cls_embedding.cpu().numpy().flatten()

    @staticmethod
    def extract_structured(metadata: dict) -> np.ndarray:
        """提取手工特征"""
        features = [
            metadata.get("duration", 0) / 60.0,
            metadata.get("has_face", 0),
            metadata.get("has_subtitle", 0),
            metadata.get("has_product", 0),
            metadata.get("has_cta", 0),
            metadata.get("face_count", 0) / 10.0,
            metadata.get("scene_changes", 0) / 20.0,
            metadata.get("text_length", 0) / 200.0,
            metadata.get("urgency_score", 0) / 5.0,
            metadata.get("pace_score", 0.5),  # fast=1, medium=0.5, slow=0
            metadata.get("hour_of_day", 12) / 24.0,
            metadata.get("day_of_week", 3) / 7.0,
        ]

        # padding到固定维度
        while len(features) < FeatureExtractor.STRUCTURED_FEATURE_DIM:
            features.append(0.0)

        return np.array(features[:FeatureExtractor.STRUCTURED_FEATURE_DIM], dtype=np.float32)

    @staticmethod
    def extract_context(audience: str, position: str, time_slot: str) -> np.ndarray:
        """提取上下文特征（人群/版位/时段）"""
        audience_map = {"male": 0, "female": 1, "all": 0.5}
        position_map = {"feed": 0, "search": 1, "video": 2, "banner": 3}
        time_map = {"morning": 0, "noon": 1, "afternoon": 2, "evening": 3, "night": 4}

        return np.array([
            audience_map.get(audience, 0.5),
            position_map.get(position, 0),
            time_map.get(time_slot, 2),
        ], dtype=np.float32)

    def extract_all(self, metadata: dict) -> CreativeFeatures:
        """提取所有特征"""
        visual = None
        if metadata.get("image_path"):
            visual = self.extract_visual(metadata["image_path"])

        text_feat = None
        if metadata.get("text"):
            text_feat = self.extract_text(metadata["text"])

        structured = self.extract_structured(metadata)
        context = self.extract_context(
            metadata.get("audience", "all"),
            metadata.get("position", "feed"),
            metadata.get("time_slot", "noon"),
        )

        return CreativeFeatures(
            visual_embedding=visual,
            text_embedding=text_feat,
            structured_features=structured,
            context_features=context,
        )
