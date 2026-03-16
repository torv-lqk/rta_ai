# -*- coding: utf-8 -*-
"""音频分析器 - Whisper ASR + 情感分析 + 节奏分析"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class AudioResult:
    """音频分析结果"""
    has_voiceover: bool = False
    transcript: str = ""
    transcript_segments: list[dict] = field(default_factory=list)
    voice_tone: str = ""
    has_bgm: bool = False
    bgm_style: str = ""
    audio_energy: float = 0.0
    audio_duration: float = 0.0
    non_speech_ratio: float = 0.0


class AudioAnalyzer:
    """音频分析引擎"""

    def __init__(self, whisper_model: str = "base", sentiment_model: str = None) -> None:
        self.whisper_model_name = whisper_model
        self.sentiment_model_name = sentiment_model
        self._whisper_model = None
        self._sentiment_pipeline = None

    def _init_whisper(self):
        if self._whisper_model is None:
            import whisper
            logger.info("Loading Whisper model: %s", self.whisper_model_name)
            self._whisper_model = whisper.load_model(self.whisper_model_name)

    def _init_sentiment(self):
        if self._sentiment_pipeline is None:
            from transformers import pipeline
            model = self.sentiment_model_name or "uer/roberta-base-finetuned-jd-binary-chinese"
            logger.info("Loading sentiment model: %s", model)
            self._sentiment_pipeline = pipeline("sentiment-analysis", model=model)

    def analyze(self, audio_path: str) -> AudioResult:
        """分析音频文件"""
        result = AudioResult()

        try:
            import librosa
            y, sr = librosa.load(audio_path, sr=16000)
            result.audio_duration = len(y) / sr
        except Exception as e:
            logger.error("Failed to load audio: %s", e)
            return result

        # ASR语音转文字
        self._init_whisper()
        try:
            import whisper
            audio = whisper.load_audio(audio_path)
            segs = self._whisper_model.transcribe(audio, language="zh", verbose=False)["segments"]

            if segs:
                result.has_voiceover = True
                result.transcript = " ".join(s["text"].strip() for s in segs)
                result.transcript_segments = [
                    {"text": s["text"].strip(), "start": s["start"], "end": s["end"]}
                    for s in segs
                ]

                # 情感分析
                self._init_sentiment()
                try:
                    sentiment = self._sentiment_pipeline(result.transcript[:500])
                    result.voice_tone = sentiment[0]["label"] if sentiment else ""
                except Exception as e:
                    logger.debug("Sentiment analysis failed: %s", e)
        except Exception as e:
            logger.error("ASR failed: %s", e)

        # BGM检测
        try:
            import librosa
            y_harmonic, y_percussive = librosa.effects.hpss(y)
            speech_energy = np.mean(y_percussive ** 2)
            total_energy = np.mean(y ** 2)
            result.non_speech_ratio = max(0, 1 - speech_energy / (total_energy + 1e-8))
            result.has_bgm = result.non_speech_ratio > 0.3

            if result.has_bgm:
                result.bgm_style = self._classify_bgm_style(y, sr)
        except Exception as e:
            logger.debug("BGM detection failed: %s", e)

        # 音频能量
        try:
            import librosa
            result.audio_energy = float(np.mean(librosa.feature.rms(y=y)))
        except Exception:
            pass

        return result

    @staticmethod
    def _classify_bgm_style(y: np.ndarray, sr: int) -> str:
        """简单BGM风格分类"""
        try:
            import librosa
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)

            if tempo < 80:
                return "slow_calm"
            elif tempo < 120:
                return "moderate"
            elif tempo < 150:
                return "upbeat"
            else:
                return "fast_intense"
        except Exception:
            return "unknown"
