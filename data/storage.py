# -*- coding: utf-8 -*-
"""统一存储接口 - 支持本地文件系统和MinIO"""
from __future__ import annotations

import io
import logging
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from config.settings import get_settings

logger = logging.getLogger(__name__)


class StorageBackend(ABC):
    """存储后端抽象基类"""

    @abstractmethod
    async def upload(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        """上传文件，返回访问URL"""
        ...

    @abstractmethod
    async def download(self, key: str) -> bytes:
        """下载文件"""
        ...

    @abstractmethod
    async def exists(self, key: str) -> bool:
        """检查文件是否存在"""
        ...

    @abstractmethod
    async def delete(self, key: str) -> bool:
        """删除文件"""
        ...

    @abstractmethod
    async def list_files(self, prefix: str = "") -> list[str]:
        """列出指定前缀的文件"""
        ...


class LocalStorageBackend(StorageBackend):
    """本地文件系统存储"""

    def __init__(self, base_path: str | None = None) -> None:
        settings = get_settings()
        self.base_path = Path(base_path or settings.local_storage_path)
        self.base_path.mkdir(parents=True, exist_ok=True)

    def _full_path(self, key: str) -> Path:
        return self.base_path / key

    async def upload(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        path = self._full_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        logger.debug("Uploaded %s (%d bytes) to local storage", key, len(data))
        return f"file://{path}"

    async def download(self, key: str) -> bytes:
        path = self._full_path(key)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {key}")
        return path.read_bytes()

    async def exists(self, key: str) -> bool:
        return self._full_path(key).exists()

    async def delete(self, key: str) -> bool:
        path = self._full_path(key)
        if path.exists():
            path.unlink()
            return True
        return False

    async def list_files(self, prefix: str = "") -> list[str]:
        base = self._full_path(prefix) if prefix else self.base_path
        if not base.exists():
            return []
        results: list[str] = []
        for f in base.rglob("*"):
            if f.is_file():
                rel = f.relative_to(self.base_path).as_posix()
                results.append(rel)
        return sorted(results)


class MinIOStorageBackend(StorageBackend):
    """MinIO对象存储"""

    def __init__(self) -> None:
        from minio import Minio
        settings = get_settings()
        self.client = Minio(
            settings.minio_endpoint,
            access_key=settings.minio_access_key,
            secret_key=settings.minio_secret_key,
            secure=settings.minio_secure,
        )
        self.bucket = settings.minio_bucket
        if not self.client.bucket_exists(self.bucket):
            self.client.make_bucket(self.bucket)
            logger.info("Created MinIO bucket: %s", self.bucket)

    async def upload(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        self.client.put_object(
            self.bucket, key, io.BytesIO(data), len(data), content_type=content_type,
        )
        logger.debug("Uploaded %s (%d bytes) to MinIO", key, len(data))
        return f"s3://{self.bucket}/{key}"

    async def download(self, key: str) -> bytes:
        response = self.client.get_object(self.bucket, key)
        try:
            return response.read()
        finally:
            response.close()
            response.release_conn()

    async def exists(self, key: str) -> bool:
        try:
            self.client.stat_object(self.bucket, key)
            return True
        except Exception:
            return False

    async def delete(self, key: str) -> bool:
        try:
            self.client.remove_object(self.bucket, key)
            return True
        except Exception:
            return False

    async def list_files(self, prefix: str = "") -> list[str]:
        objects = self.client.list_objects(self.bucket, prefix=prefix, recursive=True)
        return [obj.object_name for obj in objects]


class Storage:
    """统一存储接口 - 自动根据配置选择后端"""

    _instance: Optional[Storage] = None

    def __init__(self) -> None:
        settings = get_settings()
        if settings.storage_backend == "minio":
            self.backend: StorageBackend = MinIOStorageBackend()
            logger.info("Storage backend: MinIO")
        else:
            self.backend = LocalStorageBackend()
            logger.info("Storage backend: Local (%s)", settings.local_storage_path)

    @classmethod
    def get(cls) -> Storage:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    async def upload(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        return await self.backend.upload(key, data, content_type)

    async def download(self, key: str) -> bytes:
        return await self.backend.download(key)

    async def exists(self, key: str) -> bool:
        return await self.backend.exists(key)

    async def delete(self, key: str) -> bool:
        return await self.backend.delete(key)

    async def list_files(self, prefix: str = "") -> list[str]:
        return await self.backend.list_files(prefix)
