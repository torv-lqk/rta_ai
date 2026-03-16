# RTA AI - 广告投放素材AI系统

> 竞品素材监控 · 热点趋势感知 · AIGC素材生成 · 效果预估

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────┐
│                    RTA AI Platform                        │
├──────────────┬──────────────┬───────────────┬────────────┤
│  竞品监控     │  热点感知     │  AIGC 生成     │  效果预估   │
│              │              │               │            │
│  Meta采集     │  微博热搜     │  文案生成(LLM)  │  MMoE模型  │
│  抖音采集     │  抖音热榜     │  图片生成(SD)   │  多任务预估 │
│  AppStore    │  小红书趋势   │  视频混剪       │  综合评分   │
│  第三方平台   │  百度指数     │  DCO动态创意    │            │
│  CV/NLP分析   │  突发检测     │  数字人生成      │            │
│  规律挖掘     │  创意匹配     │               │            │
├──────────────┴──────────────┴───────────────┴────────────┤
│  FastAPI REST API · Redis · MinIO/本地存储 · FAISS向量库  │
├─────────────────────────────────────────────────────────┤
│  Docker · GPU(CUDA) · Prometheus监控                       │
└─────────────────────────────────────────────────────────┘
```

## 📦 模块说明

### 1. competitive_monitor - 竞品素材监控与拆解

| 子模块 | 功能 |
|--------|------|
| `collectors/` | 多平台素材采集（Meta/抖音/AppStore/第三方） |
| `dedup/` | 素材指纹(pHash) + 变体聚类(DBSCAN) |
| `analyzer/` | 视觉分析(CLIP/YOLO/OCR) + 音频分析(Whisper) + 文案分析 + 结构分析 |
| `insight/` | 规律挖掘 + 报表生成 |
| `scheduler.py` | 采集调度中心 |

### 2. hotspot_tracker - 热点趋势感知

| 子模块 | 功能 |
|--------|------|
| `collectors/` | 微博/抖音/小红书/百度 热点采集 |
| `aggregator.py` | 多平台聚合 + 语义去重(SBERT + DBSCAN) |
| `trend_tracker.py` | 时序追踪 + CUSUM突发检测 |
| `creative_matcher.py` | LLM热点→创意方向转化 |
| `alert_manager.py` | 多级告警(企业微信/邮件) |

### 3. creative_ai - AIGC素材生成

| 子模块 | 功能 |
|--------|------|
| `text_generator.py` | LLM文案生成(headline/script/comment + few-shot) |
| `image_generator.py` | Stable Diffusion文生图/图生图 |
| `video_remixer.py` | 视频混剪流水线(ffmpeg) |
| `dco_engine.py` | 动态创意优化(ε-greedy/Thompson/UCB/Contextual Bandit) |
| `digital_human.py` | 数字人视频生成 |

### 4. prediction - 素材效果预估

| 子模块 | 功能 |
|--------|------|
| `feature_extractor.py` | 多模态特征工程(CLIP视觉 + BERT文本 + 手工特征) |
| `model.py` | MMoE多任务模型(CTR/CVR/完播率) |
| `training.py` | 训练流水线(早停/验证/Checkpoint) |

## 🚀 快速开始

### 环境要求

- Python 3.10+
- CUDA 11.8+ (GPU推理需要)
- FFmpeg (视频处理需要)

### 安装

```bash
git clone https://github.com/torv-lqk/rta_ai.git
cd rta_ai
pip install -r requirements.txt

# Playwright浏览器（抖音采集需要）
playwright install chromium

# Whisper模型（音频分析需要，首次运行自动下载）
# CLIP模型（视觉分析需要，首次运行自动下载）
```

### 配置

```bash
cp .env.example .env
# 编辑 .env 填入API密钥等配置
```

### 启动API服务

```bash
# 开发模式
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload

# 生产模式
python -m api.app
```

API文档：http://localhost:8000/docs

## 🐳 Docker部署

```bash
# 构建并启动
docker-compose up -d

# 查看日志
docker-compose logs -f api
```

## 📡 API示例

```bash
# 健康检查
curl http://localhost:8000/health

# 竞品扫描
curl -X POST http://localhost:8000/api/v1/competitive/scan \
  -H "Content-Type: application/json" \
  -d '{"meta_advertiser_ids": ["123456"], "douyin_keywords": ["竞品品牌"]}'

# 获取热点
curl http://localhost:8000/api/v1/hotspot/latest?top_n=20

# 文案生成
curl -X POST http://localhost:8000/api/v1/creative/text/generate \
  -H "Content-Type: application/json" \
  -d '{"product": "护肤品", "selling_points": "美白保湿抗衰老", "count": 5}'

# 效果预估
curl -X POST http://localhost:8000/api/v1/prediction/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "限时优惠立即购买", "duration": 15, "has_face": true, "has_cta": true}'
```

## 🔧 配置项

参见 `.env.example`，主要配置：

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `STORAGE_BACKEND` | 存储后端(local/minio) | local |
| `REDIS_URL` | Redis连接 | redis://localhost:6379/0 |
| `LLM_API_KEY` | LLM API密钥 | - |
| `SD_API_URL` | Stable Diffusion API | http://localhost:7860 |
| `CLIP_MODEL` | CLIP模型 | ViT-L/14 |
| `WHISPER_MODEL` | Whisper模型 | base |

## 📄 License

MIT
