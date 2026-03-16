# -*- coding: utf-8 -*-
"""应用配置管理 - 基于pydantic-settings"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # 应用
    app_name: str = "RTA_AI"
    app_env: Literal["development", "staging", "production"] = "development"
    debug: bool = False
    log_level: str = "INFO"
    secret_key: str = "change-me"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 4

    # Redis
    redis_url: str = "redis://localhost:6379/0"
    redis_password: str = ""

    # MinIO
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_bucket: str = "rta-assets"
    minio_secure: bool = False

    # Storage
    storage_backend: Literal["local", "minio"] = "local"
    local_storage_path: str = "/data/rta_assets"

    # Meta
    meta_access_token: str = ""

    # 抖音
    douyin_cookies: str = ""
    douyin_headless: bool = True

    # AppGrowing
    appgrowing_api_key: str = ""
    appgrowing_api_url: str = "https://api.appgrowing.com"

    # LLM
    llm_api_key: str = ""
    llm_api_base: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4"
    llm_embedding_model: str = "text-embedding-3-small"

    # SD
    sd_api_url: str = "http://localhost:7860/sdapi/v1"
    sd_checkpoint: str = "deliberate-v3"

    # Whisper
    whisper_model: str = "base"

    # CLIP
    clip_model: str = "ViT-L/14"

    # YOLO
    yolo_model: str = "yolov8n"

    # 告警
    alert_webhook_url: str = ""
    alert_email_smtp: str = "smtp.gmail.com"
    alert_email_port: int = 587
    alert_email_user: str = ""
    alert_email_pass: str = ""
    alert_email_to: str = ""

    # 数字人
    digital_human_api_url: str = "http://localhost:8080"

    # 预估模型
    prediction_model_path: str = "/models/mmoe_latest.pt"

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        v = v.upper()
        assert v in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"), f"Invalid log level: {v}"
        return v

    @property
    def douyin_cookie_list(self) -> list[str]:
        return [c.strip() for c in self.douyin_cookies.split(",") if c.strip()]

    @property
    def alert_email_to_list(self) -> list[str]:
        return [e.strip() for e in self.alert_email_to.split(",") if e.strip()]


@lru_cache()
def get_settings() -> Settings:
    return Settings()
