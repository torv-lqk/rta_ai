# -*- coding: utf-8 -*-
"""视觉分析器 - CLIP + YOLO + OCR"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class VisualResult:
    """视觉分析结果"""
    has_human_face: bool = False
    face_count: int = 0
    face_emotions: list[str] = field(default_factory=list)
    has_product: bool = False
    has_subtitle: bool = False
    has_cta_element: bool = False
    detected_objects: list[dict] = field(default_factory=list)
    dominant_colors: list[str] = field(default_factory=list)
    scene_type: str = ""
    clip_embedding: Optional[np.ndarray] = None
    key_elements: list[dict] = field(default_factory=list)


class VisualAnalyzer:
    """视觉分析引擎

    使用CLIP提取embedding，YOLO检测目标，OCR提取文字。
    模型延迟加载，首次调用时初始化。
    """

    def __init__(
        self,
        clip_model_name: str = "ViT-L/14",
        yolo_model_name: str = "yolov8n",
    ) -> None:
        self.clip_model_name = clip_model_name
        self.yolo_model_name = yolo_model_name
        self._clip_model = None
        self._clip_processor = None
        self._yolo_model = None
        self._ocr = None

    def _init_clip(self):
        """延迟加载CLIP模型"""
        if self._clip_model is None:
            from transformers import CLIPModel, CLIPProcessor
            logger.info("Loading CLIP model: %s", self.clip_model_name)
            self._clip_model = CLIPModel.from_pretrained(self.clip_model_name)
            self._clip_processor = CLIPProcessor.from_pretrained(self.clip_model_name)
            self._clip_model.eval()

    def _init_yolo(self):
        """延迟加载YOLO模型"""
        if self._yolo_model is None:
            from ultralytics import YOLO
            logger.info("Loading YOLO model: %s", self.yolo_model_name)
            self._yolo_model = YOLO(self.yolo_model_name)

    def _init_ocr(self):
        """延迟加载OCR"""
        if self._ocr is None:
            from paddleocr import PaddleOCR
            self._ocr = PaddleOCR(lang="ch", use_angle_cls=True, show_log=False)

    def analyze_frame(self, frame: np.ndarray) -> VisualResult:
        """分析单帧图像"""
        result = VisualResult()

        # YOLO目标检测
        self._init_yolo()
        detections = self._yolo_model(frame, verbose=False)
        for det in detections:
            for box in det.boxes:
                cls_id = int(box.cls[0])
                cls_name = det.names[cls_id]
                conf = float(box.conf[0])

                result.detected_objects.append({
                    "class": cls_name,
                    "confidence": round(conf, 3),
                    "bbox": box.xyxy[0].tolist(),
                })

                if cls_name == "person" and conf > 0.5:
                    result.has_human_face = True
                    result.face_count += 1
                if conf > 0.5 and cls_name in ("cell phone", "bottle", "cup", "book", "laptop"):
                    result.has_product = True
                if conf > 0.5 and cls_name in ("remote",):
                    result.has_cta_element = True

        # OCR
        self._init_ocr()
        try:
            ocr_result = self._ocr.ocr(frame, cls=True)
            if ocr_result and ocr_result[0]:
                result.has_subtitle = True
                for line in ocr_result[0]:
                    text = line[1][0]
                    confidence = line[1][1]
                    if confidence > 0.5 and len(text.strip()) > 1:
                        result.key_elements.append({
                            "type": "text",
                            "content": text.strip(),
                            "confidence": round(confidence, 3),
                        })
        except Exception as e:
            logger.debug("OCR failed: %s", e)

        # 主色调
        result.dominant_colors = self._extract_dominant_colors(frame)

        return result

    def analyze_video(self, video_path: str, sample_frames: int = 5) -> VisualResult:
        """分析视频（采样关键帧）"""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return VisualResult()

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        interval = max(1, total // sample_frames)

        all_results = []
        clip_embeddings = []

        for i in range(0, total, interval):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if not ret:
                continue

            r = self.analyze_frame(frame)
            all_results.append(r)

            # CLIP embedding
            self._init_clip()
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            inputs = self._clip_processor(images=img, return_tensors="pt")
            with torch.no_grad():
                features = self._clip_model.get_image_features(**inputs)
                clip_embeddings.append(features.cpu().numpy())

        cap.release()

        if not all_results:
            return VisualResult()

        # 合并结果
        merged = VisualResult(
            has_human_face=any(r.has_human_face for r in all_results),
            face_count=max(r.face_count for r in all_results),
            has_product=any(r.has_product for r in all_results),
            has_subtitle=any(r.has_subtitle for r in all_results),
            has_cta_element=any(r.has_cta_element for r in all_results),
            detected_objects=all_results[0].detected_objects,
            dominant_colors=all_results[0].dominant_colors,
        )
        merged.face_emotions = [e for r in all_results for e in r.face_emotions]
        merged.key_elements = [e for r in all_results for e in r.key_elements]

        if clip_embeddings:
            import torch
            merged.clip_embedding = np.mean(np.concatenate(clip_embeddings, axis=0), axis=0)

        return merged

    def get_clip_embedding(self, frame: np.ndarray) -> np.ndarray:
        """获取单帧的CLIP embedding"""
        self._init_clip()
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        inputs = self._clip_processor(images=img, return_tensors="pt")
        with torch.no_grad():
            features = self._clip_model.get_image_features(**inputs)
            return features.cpu().numpy().flatten()

    @staticmethod
    def _extract_dominant_colors(frame: np.ndarray, top_k: int = 3) -> list[str]:
        """提取主色调"""
        try:
            from sklearn.cluster import MiniBatchKMeans

            small = cv2.resize(frame, (50, 50))
            pixels = small.reshape(-1, 3).astype(np.float32)

            kmeans = MiniBatchKMeans(n_clusters=top_k, random_state=42)
            kmeans.fit(pixels)

            colors = []
            for center in kmeans.cluster_centers_.astype(int):
                b, g, r = center
                colors.append(f"#{r:02x}{g:02x}{b:02x}")
            return colors
        except Exception:
            return []

    def classify_scene(self, frame: np.ndarray) -> str:
        """场景分类"""
        self._init_clip()
        scenes = ["indoor room", "outdoor street", "office", "home interior",
                  "restaurant", "nature", "studio", "factory", "classroom", "gym"]

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        inputs = self._clip_processor(
            text=scenes,
            images=img,
            return_tensors="pt",
            padding=True,
        )
        with torch.no_grad():
            outputs = self._clip_model(**inputs)
            logits = outputs.logits_per_image[0]
            probs = logits.softmax(dim=0)
            best_idx = probs.argmax().item()
            return scenes[best_idx]


# 避免顶层import torch导致的启动开销
def __import_torch():
    import torch
    return torch
