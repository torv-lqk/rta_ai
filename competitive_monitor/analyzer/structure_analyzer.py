# -*- coding: utf-8 -*-
"""结构分析器 - 节奏、时间线、hook时机"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class StructureResult:
    total_duration: float = 0.0
    keyframe_timestamps: list[float] = field(default_factory=list)
    hook_in_first_3s: bool = False
    scene_change_count: int = 0
    average_scene_duration: float = 0.0
    text_appearance_timing: list[float] = field(default_factory=list)
    product_appear_time: Optional[float] = None
    cta_appear_time: Optional[float] = None
    pace_score: str = "medium"  # fast / medium / slow
    visual_complexity: float = 0.0


class StructureAnalyzer:
    """视频结构分析器"""

    def analyze(self, video_path: str) -> StructureResult:
        """分析视频结构"""
        result = StructureResult()

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error("Cannot open video: %s", video_path)
            return result

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        result.total_duration = round(total_frames / max(fps, 1), 1)

        # 逐帧分析（降采样加速）
        sample_interval = max(1, int(fps / 2))  # 每0.5秒采样一帧
        prev_gray = None
        scene_changes = []
        timestamps = []

        for frame_idx in range(0, total_frames, sample_interval):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                break

            timestamp = frame_idx / max(fps, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (160, 90))

            if prev_gray is not None:
                diff = np.abs(np.array(gray, dtype=np.int16) - np.array(prev_gray, dtype=np.int16))
                mean_diff = diff.mean()
                if mean_diff > 25.0:
                    scene_changes.append(timestamp)
                    timestamps.append(timestamp)

            prev_gray = gray

        cap.release()

        result.keyframe_timestamps = timestamps
        result.scene_change_count = len(scene_changes)

        if scene_changes:
            result.average_scene_duration = round(
                result.total_duration / max(len(scene_changes), 1), 1
            )

        # 前3秒是否有场景变化（hook判断）
        result.hook_in_first_3s = any(t < 3.0 for t in scene_changes)

        # 节奏评分
        if result.total_duration > 0:
            changes_per_second = len(scene_changes) / result.total_duration
            if changes_per_second > 0.5:
                result.pace_score = "fast"
            elif changes_per_second < 0.15:
                result.pace_score = "slow"
            else:
                result.pace_score = "medium"

        # 视觉复杂度（基于帧间差异的方差）
        if len(scene_changes) > 2:
            intervals = np.diff(scene_changes)
            result.visual_complexity = round(float(np.std(intervals)), 2)

        return result
