# -*- coding: utf-8 -*-
"""素材指纹提取 - 基于pHash的视频/图片指纹"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import cv2
import imagehash
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def extract_keyframes(
    video_path: str,
    method: str = "scene",
    threshold: float = 30.0,
    max_frames: int = 20,
) -> list[np.ndarray]:
    """从视频中提取关键帧

    Args:
        video_path: 视频文件路径
        method: scene(场景切换) / uniform(均匀采样) / motion(运动检测)
        threshold: 帧差阈值
        max_frames: 最大帧数
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error("Cannot open video: %s", video_path)
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if method == "scene":
        frames = _scene_detect(cap, threshold, max_frames)
    elif method == "uniform":
        frames = _uniform_sample(cap, total_frames, max_frames)
    elif method == "motion":
        frames = _motion_detect(cap, threshold, max_frames)
    else:
        frames = _scene_detect(cap, threshold, max_frames)

    cap.release()
    return frames


def _scene_detect(cap: cv2.VideoCapture, threshold: float, max_frames: int) -> list[np.ndarray]:
    """基于场景变化的检测"""
    frames = []
    prev_gray = None
    count = 0

    while count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (160, 90))

        if prev_gray is not None:
            diff = np.abs(np.array(gray, dtype=np.int16) - np.array(prev_gray, dtype=np.int16))
            if diff.mean() > threshold:
                frames.append(frame)
                count += 1

        prev_gray = gray

    return frames


def _uniform_sample(cap: cv2.VideoCapture, total_frames: int, max_frames: int) -> list[np.ndarray]:
    """均匀采样"""
    frames = []
    interval = max(1, total_frames // max_frames)

    for i in range(0, total_frames, interval):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if ret:
            frames.append(frame)

    return frames


def _motion_detect(cap: cv2.VideoCapture, threshold: float, max_frames: int) -> list[np.ndarray]:
    """基于运动量的检测"""
    frames = []
    prev_gray = None
    count = 0

    while count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (160, 90))

        if prev_gray is not None:
            diff = cv2.absdiff(prev_gray, gray)
            motion = diff.mean()
            if motion > threshold:
                frames.append(frame)
                count += 1

        prev_gray = gray

    return frames


def compute_phash(frame: np.ndarray, hash_size: int = 16) -> imagehash.ImageHash:
    """计算单帧的感知哈希"""
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame_rgb).resize((256, 256), Image.LANCZOS)
    return imagehash.phash(img, hash_size=hash_size)


def compute_video_fingerprint(
    video_path: str,
    hash_size: int = 16,
    method: str = "scene",
) -> list[imagehash.ImageHash]:
    """计算视频指纹序列

    Returns:
        pHash列表，每个元素代表一个关键帧的指纹
    """
    if not Path(video_path).exists():
        logger.error("Video not found: %s", video_path)
        return []

    keyframes = extract_keyframes(video_path, method=method)
    hashes = [compute_phash(frame, hash_size) for frame in keyframes]
    return hashes


def compute_image_fingerprint(image_path: str, hash_size: int = 16) -> list[imagehash.ImageHash]:
    """计算图片指纹"""
    img = Image.open(image_path).convert("RGB").resize((256, 256), Image.LANCZOS)
    return [imagehash.phash(img, hash_size=hash_size)]


def fingerprint_similarity(fp1: list[imagehash.ImageHash], fp2: list[imagehash.ImageHash], threshold: int = 10) -> float:
    """计算两组指纹的相似度（贪心匹配）

    Args:
        fp1: 第一组指纹
        fp2: 第二组指纹
        threshold: 汉明距离阈值，小于此值视为匹配

    Returns:
        相似度 0.0 ~ 1.0
    """
    if not fp1 or not fp2:
        return 0.0

    matched = 0
    used = set()

    for h1 in fp1:
        best_idx = -1
        best_dist = threshold + 1
        for i, h2 in enumerate(fp2):
            if i in used:
                continue
            dist = h1 - h2
            if dist < best_dist:
                best_dist = dist
                best_idx = i

        if best_idx >= 0:
            matched += 1
            used.add(best_idx)

    return matched / max(len(fp1), len(fp2))
