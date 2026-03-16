# -*- coding: utf-8 -*-
"""视频混剪流水线"""
from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RemixConfig:
    """混剪配置"""
    source_videos: list[str] = field(default_factory=list)
    source_images: list[str] = field(default_factory=list)
    output_path: str = "output.mp4"
    duration: float = 15.0
    fps: int = 30
    resolution: tuple[int, int] = (1080, 1920)
    transitions: bool = True
    bgm_path: str = ""
    subtitle_text: str = ""
    tts_text: str = ""


class VideoRemixer:
    """视频混剪引擎"""

    def remix(self, config: RemixConfig) -> str:
        """执行视频混剪

        Args:
            config: 混剪配置

        Returns:
            输出视频文件路径
        """
        logger.info("Starting video remix: %d sources, %.1fs target",
                     len(config.source_videos), config.duration)

        # Step 1: 提取所有素材的关键帧
        all_frames = []
        for video_path in config.source_videos:
            frames = self._extract_frames(video_path, config.fps)
            all_frames.extend(frames)

        for img_path in config.source_images:
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, config.resolution)
                for _ in range(config.fps * 2):  # 每张图片显示2秒
                    all_frames.append(img)

        if not all_frames:
            raise ValueError("No source frames available")

        # Step 2: 选择帧序列（简单实现：均匀采样）
        target_frames = int(config.duration * config.fps)
        indices = np.linspace(0, len(all_frames) - 1, target_frames, dtype=int)
        selected_frames = [all_frames[i] for i in indices]

        # Step 3: 添加转场效果
        if config.transitions:
            selected_frames = self._add_transitions(selected_frames)

        # Step 4: 写入临时视频文件
        temp_video = tempfile.mktemp(suffix=".mp4")
        self._write_video(selected_frames, temp_video, config.fps, config.resolution)

        # Step 5: 添加BGM
        final_path = config.output_path
        if config.bgm_path:
            self._add_audio(temp_video, config.bgm_path, final_path)
            os.unlink(temp_video)
        else:
            os.rename(temp_video, final_path)

        logger.info("Video remix complete: %s", final_path)
        return final_path

    @staticmethod
    def _extract_frames(video_path: str, fps: int) -> list[np.ndarray]:
        cap = cv2.VideoCapture(video_path)
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()
        return frames

    @staticmethod
    def _add_transitions(frames: list[np.ndarray]) -> list[np.ndarray]:
        """在场景切换处添加淡入淡出效果"""
        result = []
        fade_frames = 5

        for i, frame in enumerate(frames):
            if i < fade_frames:
                # 淡入
                alpha = i / fade_frames
                blended = cv2.addWeighted(frame, alpha, frame, 0, 0)
                result.append(blended)
            elif i >= len(frames) - fade_frames:
                # 淡出
                alpha = (len(frames) - i) / fade_frames
                black = np.zeros_like(frame)
                blended = cv2.addWeighted(frame, alpha, black, 1 - alpha, 0)
                result.append(blended)
            else:
                result.append(frame)

        return result

    @staticmethod
    def _write_video(frames: list[np.ndarray], path: str, fps: int, resolution: tuple) -> None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(path, fourcc, fps, resolution)

        for frame in frames:
            resized = cv2.resize(frame, resolution)
            writer.write(resized)

        writer.release()

    @staticmethod
    def _add_audio(video_path: str, audio_path: str, output_path: str) -> None:
        """使用ffmpeg添加音频"""
        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-i", audio_path,
            "-c:v", "copy",
            "-c:a", "aac",
            "-shortest",
            output_path,
        ]
        try:
            subprocess.run(cmd, capture_output=True, check=True, timeout=60)
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            logger.error("ffmpeg add audio failed: %s", e)
