# -*- coding: utf-8 -*-
"""报表生成器"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class ReportGenerator:
    """竞品监控报表生成"""

    def generate_daily_report(
        self,
        new_creatives: list,
        trending_creatives: list,
        patterns: dict | None = None,
    ) -> str:
        """生成每日竞品素材报告"""
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        report_lines = [
            f"# 竞品素材监控日报",
            f"生成时间：{now}",
            "",
            "## 📊 概览",
            f"- 新发现素材：{len(new_creatives)} 条",
            f"- 持续活跃素材：{len(trending_creatives)} 条",
            "",
        ]

        # 新素材列表
        if new_creatives:
            report_lines.append("## 🆕 新发现素材")
            report_lines.append("")
            for c in new_creatives[:20]:
                report_lines.append(f"- **[{c.source}]** {c.title[:50]}")
                if c.competitor:
                    report_lines.append(f"  - 竞品：{c.competitor}")
                report_lines.append("")

        # 活跃素材
        if trending_creatives:
            report_lines.append("## 🔥 持续活跃素材（投放>7天）")
            report_lines.append("")
            for c in trending_creatives[:20]:
                duration = c.duration_days or "?"
                report_lines.append(f"- **[{c.source}]** {c.title[:50]} (投放{duration}天)")
                report_lines.append("")

        # 规律洞察
        if patterns:
            report_lines.append("## 💡 规律洞察")
            report_lines.append("")
            for rec in patterns.get("recommendations", []):
                report_lines.append(f"- {rec}")
            report_lines.append("")

        return "\n".join(report_lines)

    def generate_json_report(self, data: dict) -> str:
        """生成JSON格式报告"""
        return json.dumps(data, ensure_ascii=False, indent=2)

    def save_report(self, report: str, output_dir: str = "/data/reports", filename: str | None = None) -> str:
        """保存报告到文件"""
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)

        if filename is None:
            filename = f"report_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.md"

        filepath = path / filename
        filepath.write_text(report, encoding="utf-8")
        logger.info("Report saved to %s", filepath)
        return str(filepath)
