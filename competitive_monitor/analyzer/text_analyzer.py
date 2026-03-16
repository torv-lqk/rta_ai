# -*- coding: utf-8 -*-
"""文案分析器 - OCR文本 + NLP分析"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class TextAnalysisResult:
    headline: str = ""
    selling_points: list[str] = field(default_factory=list)
    cta_type: str = ""
    sentiment: str = ""
    urgency_level: int = 0
    hook_type: str = ""
    hook_keywords: list[str] = field(default_factory=list)
    all_text: str = ""
    word_count: int = 0


class TextAnalyzer:
    """文案分析引擎"""

    CTA_PATTERNS = [
        "立即下载", "点击领取", "免费试用", "马上加入",
        "限时优惠", "了解更多", "戳这里", "一键获取",
        "马上预约", "立即购买", "点击了解", "免费领取",
    ]

    URGENCY_WORDS = [
        "限时", "仅剩", "最后", "今天", "马上", "立即",
        "错过", "倒计时", "独家", "首发", "秒杀",
        "即将涨价", "名额有限", "售罄", "抢购",
    ]

    HOOK_PATTERNS = {
        "question": [r"你知道.*吗", r"为什么.*", r"如何.*", r"怎样.*", r"\?.*"],
        "conflict": [r"别再.*了", r"还在.*吗", r"不要再.*", r"竟然.*"],
        "data": [r"\d+万", r"\d+亿", r"\d+%", r"节省\d+", r"\d+倍", r"第\d"],
        "story": [r"我.*的时候", r"之前.*现在", r"从.*到.*"],
        "contrast": [r"之前.*现在", r"别人.*我们", r"普通.*高级"],
    }

    def analyze(self, text: str, extra_text: str = "") -> TextAnalysisResult:
        """分析文案"""
        full_text = (text + " " + extra_text).strip()
        result = TextAnalysisResult(all_text=full_text, word_count=len(full_text))

        if not full_text:
            return result

        # 提取标题（取第一句话或前30字）
        result.headline = self._extract_headline(full_text)

        # 卖点提取
        result.selling_points = self._extract_selling_points(full_text)

        # CTA识别
        result.cta_type = self._detect_cta(full_text)

        # 紧迫感评分
        result.urgency_level = self._calc_urgency(full_text)

        # Hook类型
        result.hook_type, result.hook_keywords = self._detect_hook(full_text)

        # 情感倾向
        result.sentiment = self._detect_sentiment(full_text)

        return result

    def analyze_with_llm(self, text: str, llm_client=None) -> TextAnalysisResult:
        """使用LLM增强分析"""
        base = self.analyze(text)

        if llm_client is None:
            return base

        prompt = f"""分析以下广告文案，返回JSON格式：
文案：{text}

请提取：
1. headline: 核心标题（一句话）
2. selling_points: 卖点列表
3. cta_type: 行动号召类型
4. hook_type: hook类型（提问/冲突/数据/故事/对比）
5. target_emotion: 目标情绪（信任/紧迫/好奇/渴望/恐惧）
6. audience: 目标人群

只返回JSON，不要其他内容。"""

        try:
            import json
            response = llm_client.chat(prompt, temperature=0.3)
            llm_result = json.loads(response)
            base.selling_points = llm_result.get("selling_points", base.selling_points)
            base.hook_type = llm_result.get("hook_type", base.hook_type)
        except Exception as e:
            logging.getLogger(__name__).debug("LLM analysis failed: %s", e)

        return base

    @staticmethod
    def _extract_headline(text: str) -> str:
        sentences = re.split(r"[。！？\n]", text)
        for s in sentences:
            s = s.strip()
            if 5 <= len(s) <= 40:
                return s
        return text[:30].strip()

    @staticmethod
    def _extract_selling_points(text: str) -> list[str]:
        patterns = [
            r"[，,；;](.{5,25}?)[，,；;。！]",
            r"(.{5,25}?)(?:优势|特点|亮点|效果)",
        ]
        points = set()
        for p in patterns:
            for m in re.finditer(p, text):
                match = m.group(1).strip()
                if len(match) >= 4:
                    points.add(match)
        return list(points)[:10]

    def _detect_cta(self, text: str) -> str:
        for cta in self.CTA_PATTERNS:
            if cta in text:
                return cta
        return ""

    def _calc_urgency(self, text: str) -> int:
        return sum(1 for w in self.URGENCY_WORDS if w in text)

    def _detect_hook(self, text: str) -> tuple[str, list[str]]:
        text_prefix = text[:100]
        for hook_type, patterns in self.HOOK_PATTERNS.items():
            matched = []
            for p in patterns:
                m = re.search(p, text_prefix)
                if m:
                    matched.append(m.group())
            if matched:
                return hook_type, matched
        return "other", []

    @staticmethod
    def _detect_sentiment(text: str) -> str:
        positive_words = ["好", "棒", "优秀", "推荐", "值得", "惊喜", "喜欢"]
        negative_words = ["差", "糟", "问题", "失败", "失望", "讨厌"]
        pos = sum(1 for w in positive_words if w in text)
        neg = sum(1 for w in negative_words if w in text)
        if pos > neg:
            return "positive"
        elif neg > pos:
            return "negative"
        return "neutral"
