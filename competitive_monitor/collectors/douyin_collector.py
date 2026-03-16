# -*- coding: utf-8 -*-
"""抖音广告素材采集器 - 基于Playwright"""
from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from typing import Optional

from competitive_monitor.collectors.base import BaseCollector, CreativeData

logger = logging.getLogger(__name__)


class CookieManager:
    """Cookie池管理"""

    def __init__(self, cookies: list[str], cooldown_seconds: int = 1800) -> None:
        self.cookies = cookies
        self.cooldown = cooldown_seconds
        self.state: dict[str, dict] = {}
        for i, c in enumerate(cookies):
            self.state[f"cookie_{i}"] = {"cookie": c, "last_used": 0, "fail_count": 0}

    def get_available(self) -> Optional[str]:
        now = time.time()
        for name, s in self.state.items():
            if s["fail_count"] >= 5:
                continue
            if now - s["last_used"] > self.cooldown:
                s["last_used"] = now
                return s["cookie"]
        return None

    def report_success(self, cookie: str) -> None:
        for name, s in self.state.items():
            if s["cookie"] == cookie:
                s["fail_count"] = 0
                break

    def report_failure(self, cookie: str) -> None:
        for name, s in self.state.items():
            if s["cookie"] == cookie:
                s["fail_count"] += 1
                logger.warning("Cookie %s fail_count=%d", name, s["fail_count"])
                break

    @property
    def available_count(self) -> int:
        now = time.time()
        return sum(
            1 for s in self.state.values()
            if s["fail_count"] < 5 and (now - s["last_used"] > self.cooldown)
        )


class DouyinCollector(BaseCollector):
    """抖音广告素材采集

    方案1: 巨量星图/巨量引擎后台（需要登录态）
    方案2: 刷信息流识别广告内容
    """

    def __init__(self, cookies: list[str] | None = None, headless: bool = True) -> None:
        super().__init__()
        self.headless = headless
        self.cookie_manager = CookieManager(cookies or []) if cookies else None

    async def collect(self, keywords: list[str] | None = None, scroll_pages: int = 10, **kwargs) -> list[CreativeData]:
        """采集抖音广告素材

        Args:
            keywords: 搜索关键词列表
            scroll_pages: 信息流滚动页数
        """
        if keywords:
            return await self._collect_by_search(keywords)
        return await self._collect_by_feed(scroll_pages)

    async def _collect_by_search(self, keywords: list[str]) -> list[CreativeData]:
        """通过搜索采集"""
        all_creatives = []
        try:
            from playwright.async_api import async_playwright

            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=self.headless)
                context = await self._create_context(browser)

                for keyword in keywords:
                    try:
                        page = await context.new_page()
                        await page.goto("https://www.douyin.com/search/" + keyword, wait_until="networkidle")
                        await asyncio.sleep(random.uniform(2, 4))

                        # 等待搜索结果加载
                        cards = await page.query_selector_all('[data-e2e="search-common-video"]')
                        for card in cards[:20]:
                            creative = await self._parse_card(card)
                            if creative:
                                all_creatives.append(creative)

                        await page.close()
                        await asyncio.sleep(random.uniform(1, 3))
                    except Exception as e:
                        logger.error("Failed to search keyword '%s': %s", keyword, e)

                await browser.close()
        except ImportError:
            logger.error("Playwright not installed. Run: pip install playwright && playwright install chromium")
        except Exception as e:
            logger.error("Douyin search collection failed: %s", e)

        logger.info("Collected %d creatives from Douyin search", len(all_creatives))
        return all_creatives

    async def _collect_by_feed(self, scroll_pages: int = 10) -> list[CreativeData]:
        """通过刷信息流采集广告"""
        all_creatives = []
        try:
            from playwright.async_api import async_playwright

            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=self.headless)
                context = await self._create_context(browser)
                page = await context.new_page()
                await page.goto("https://www.douyin.com/", wait_until="networkidle")

                for i in range(scroll_pages):
                    await asyncio.sleep(random.uniform(1.5, 3.0))

                    # 检测广告标识
                    ad_selectors = [
                        '[data-e2e="feed-card"]:has(.ad)',
                        '[class*="ad-"]',
                        'text=广告',
                    ]
                    ad_elements = []
                    for selector in ad_selectors:
                        ads = await page.query_selector_all(selector)
                        ad_elements.extend(ads)

                    for ad_el in ad_elements:
                        creative = await self._parse_card(ad_el)
                        if creative:
                            all_creatives.append(creative)

                    # 模拟滑动
                    await page.evaluate("window.scrollBy(0, window.innerHeight)")
                    await asyncio.sleep(random.uniform(1, 2))

                await browser.close()
        except ImportError:
            logger.error("Playwright not installed")
        except Exception as e:
            logger.error("Douyin feed collection failed: %s", e)

        logger.info("Collected %d creatives from Douyin feed", len(all_creatives))
        return all_creatives

    async def _create_context(self, browser):
        """创建带反检测的浏览器上下文"""
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            viewport={"width": 1920, "height": 1080},
            locale="zh-CN",
        )

        if self.cookie_manager:
            cookie_str = self.cookie_manager.get_available()
            if cookie_str:
                try:
                    cookies = json.loads(cookie_str)
                    await context.add_cookies(cookies)
                except json.JSONDecodeError:
                    logger.warning("Invalid cookie format, skipping")

        return context

    async def _parse_card(self, element) -> Optional[CreativeData]:
        """解析广告卡片元素"""
        try:
            title_el = await element.query_selector('[data-e2e="video-title"]') or await element.query_selector("h3")
            title = await title_el.inner_text() if title_el else ""

            video_el = await element.query_selector("video")
            video_url = ""
            if video_el:
                src = await video_el.get_attribute("src")
                video_url = src or ""

            img_el = await element.query_selector("img")
            image_url = ""
            if img_el:
                src = await img_el.get_attribute("src")
                image_url = src or ""

            return CreativeData(
                source="douyin",
                ad_id=f"dy_{hash(title) % 10**10}",
                title=title,
                video_urls=[video_url] if video_url else [],
                image_urls=[image_url] if image_url else [],
                captured_at=__import__("datetime").datetime.utcnow().isoformat(),
            )
        except Exception as e:
            logger.debug("Failed to parse card: %s", e)
            return None
