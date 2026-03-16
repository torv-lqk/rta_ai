# -*- coding: utf-8 -*-
"""热点告警管理"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timezone

import aiohttp

from hotspot_tracker import HotTopic

logger = logging.getLogger(__name__)

DEFAULT_RULES = [
    {
        "type": "burst",
        "priority": "high",
        "keywords": ["护肤", "美妆", "医美", "减肥", "健康", "职场", "AI", "大模型"],
        "action": "立即评估是否跟进，2小时内出创意方案",
    },
    {
        "type": "category_match",
        "priority": "normal",
        "categories": ["消费趋势", "生活方式", "职场", "搜索趋势"],
        "action": "纳入每日创意参考",
    },
    {
        "type": "crisis",
        "priority": "critical",
        "keywords": ["翻车", "吐槽", "差评", "维权", "下架", "处罚"],
        "action": "⚠️ 负面热点预警，检查是否涉及品牌",
    },
]


class AlertManager:
    """热点告警管理"""

    def __init__(
        self,
        webhook_url: str = "",
        email_smtp: str = "",
        email_user: str = "",
        email_pass: str = "",
        email_to: str = "",
    ) -> None:
        self.webhook_url = webhook_url
        self.email_smtp = email_smtp
        self.email_user = email_user
        self.email_pass = email_pass
        self.email_to_list = [e.strip() for e in email_to.split(",") if e.strip()]
        self.rules = DEFAULT_RULES
        self._recent_alerts: set[str] = set()

    def check(self, hotspots: list[HotTopic]) -> list[dict]:
        """检查是否需要告警"""
        alerts = []

        for hotspot in hotspots:
            for rule in self.rules:
                if self._match(hotspot, rule):
                    alert_key = f"{rule['type']}:{hotspot.title[:20]}"
                    if alert_key in self._recent_alerts:
                        continue

                    alerts.append({
                        "type": rule["type"],
                        "priority": rule["priority"],
                        "hotspot": hotspot.title,
                        "source": hotspot.source,
                        "heat": hotspot.heat_score,
                        "action": rule["action"],
                    })
                    self._recent_alerts.add(alert_key)

        # 清理超过1小时的缓存
        if len(self._recent_alerts) > 1000:
            self._recent_alerts.clear()

        return alerts

    def _match(self, hotspot: HotTopic, rule: dict) -> bool:
        for kw in rule.get("keywords", []):
            if kw in hotspot.title:
                return True
        if hotspot.category in rule.get("categories", []):
            return True
        return False

    async def send_alerts(self, alerts: list[dict]) -> None:
        """发送告警通知"""
        for alert in alerts:
            message = self._format(alert)

            if alert["priority"] == "critical":
                await self._send_webhook(message)
            elif alert["priority"] == "high" and self.webhook_url:
                await self._send_webhook(message)
            else:
                logger.info("[ALERT %s] %s", alert["priority"], message)

    async def _send_webhook(self, message: str) -> None:
        if not self.webhook_url:
            return
        try:
            async with aiohttp.ClientSession() as session:
                await session.post(
                    self.webhook_url,
                    json={"msgtype": "text", "text": {"content": message}},
                    timeout=aiohttp.ClientTimeout(total=10),
                )
        except Exception as e:
            logger.error("Webhook send failed: %s", e)

    @staticmethod
    def _format(alert: dict) -> str:
        emoji = {"critical": "🔴", "high": "🟠", "normal": "🟢"}.get(alert["priority"], "⚪")
        return (
            f"{emoji} [{alert['priority'].upper()}] 热点告警\n"
            f"标题：{alert['hotspot']}\n"
            f"平台：{alert['source']} | 热度：{alert['heat']:.0f}\n"
            f"建议：{alert['action']}"
        )
