# -*- coding: utf-8 -*-
"""FastAPI主应用"""
from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator

from api.models.schemas import HealthOut

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    app = FastAPI(
        title="RTA AI - 广告投放素材AI系统",
        description="竞品监控、热点感知、AIGC素材生成、效果预估",
        version="0.1.0",
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 注册路由
    from api.routes.competitive import router as competitive_router
    from api.routes.hotspot import router as hotspot_router
    from api.routes.creative import router as creative_router
    from api.routes.prediction import router as prediction_router

    app.include_router(competitive_router)
    app.include_router(hotspot_router)
    app.include_router(creative_router)
    app.include_router(prediction_router)

    @app.get("/health", response_model=HealthOut)
    async def health():
        return HealthOut()

    @app.get("/")
    async def root():
        return {"message": "RTA AI System", "docs": "/docs"}

    # Prometheus
    Instrumentator().instrument(app).expose(app, endpoint="/metrics")

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    from config.settings import get_settings
    settings = get_settings()
    uvicorn.run(app, host=settings.api_host, port=settings.api_port)
