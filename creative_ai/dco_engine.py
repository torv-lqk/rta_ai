# -*- coding: utf-8 -*-
"""动态创意优化(DCO)引擎 - Multi-Armed Bandit"""
from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class CreativeComponent:
    """创意组件"""
    component_id: str
    component_type: str  # title / image / cta / price / bgm
    content: str
    metadata: dict = field(default_factory=dict)


@dataclass
class CreativeCombination:
    """创意组合"""
    combo_id: str
    components: dict[str, CreativeComponent]  # {type: component}
    impressions: int = 0
    clicks: int = 0
    conversions: int = 0
    ctr: float = 0.0
    cvr: float = 0.0
    score: float = 0.0
    is_active: bool = True


class DCOSlot:
    """单臂Bandit（ε-greedy + Thompson Sampling）"""

    def __init__(self, combination: CreativeCombination, epsilon: float = 0.1) -> None:
        self.combo = combination
        self.epsilon = epsilon
        self.alpha = 1.0  # Beta分布参数（成功）
        self.beta = 1.0   # Beta分布参数（失败）

    def should_explore(self) -> bool:
        return random.random() < self.epsilon

    def thompson_sample(self) -> float:
        return random.betavariate(self.alpha, self.beta)

    def update(self, clicks: int, impressions: int) -> None:
        successes = clicks
        failures = max(0, impressions - clicks)
        self.alpha += successes
        self.beta += failures
        self.combo.impressions += impressions
        self.combo.clicks += clicks
        self.combo.ctr = self.combo.clicks / max(self.combo.impressions, 1)
        logger.debug("Updated combo %s: alpha=%.1f beta=%.1f ctr=%.4f",
                      self.combo.combo_id, self.alpha, self.beta, self.combo.ctr)


class DCOEngine:
    """动态创意优化引擎

    支持策略：
    - epsilon_greedy: ε-贪心
    - thompson_sampling: Thompson采样
    - contextual: 上下文Bandit（根据用户特征选组合）
    - ucb: Upper Confidence Bound
    """

    def __init__(
        self,
        strategy: str = "thompson_sampling",
        epsilon: float = 0.1,
        explore_decay: float = 0.995,
        min_impressions: int = 100,
       淘汰_ratio: float = 0.2,
    ) -> None:
        self.strategy = strategy
        self.epsilon = epsilon
        self.explore_decay = explore_decay
        self.min_impressions = min_impressions
        self.elimination_ratio = 淘汰_ratio
        self.slots: dict[str, DCOSlot] = {}
        self.total_rounds = 0

    def register_combination(self, combo: CreativeCombination) -> None:
        self.slots[combo.combo_id] = DCOSlot(combo, self.epsilon)

    def register_components(
        self,
        titles: list[CreativeComponent],
        images: list[CreativeComponent],
        ctas: list[CreativeComponent],
        prices: list[CreativeComponent] | None = None,
    ) -> list[CreativeCombination]:
        """注册组件库并生成所有组合"""
        import itertools
        all_components = {"title": titles, "image": images, "cta": ctas}
        if prices:
            all_components["price"] = prices

        combos = []
        keys = list(all_components.keys())
        for values in itertools.product(*[all_components[k] for k in keys]):
            comp_map = {k: v for k, v in zip(keys, values)}
            combo_id = "_".join(v.content[:8] for v in values)
            combo = CreativeCombination(
                combo_id=combo_id,
                components=comp_map,
            )
            combos.append(combo)
            self.register_combination(combo)

        logger.info("Registered %d creative combinations", len(combos))
        return combos

    def select(self, context: dict | None = None) -> CreativeCombination:
        """选择下一个要展示的创意组合"""
        active = [s for s in self.slots.values() if s.combo.is_active]
        if not active:
            raise ValueError("No active combinations")

        self.total_rounds += 1

        if self.strategy == "epsilon_greedy":
            return self._select_epsilon_greedy(active)
        elif self.strategy == "thompson_sampling":
            return self._select_thompson(active)
        elif self.strategy == "ucb":
            return self._select_ucb(active)
        elif self.strategy == "contextual":
            return self._select_contextual(active, context)
        else:
            return self._select_thompson(active)

    def _select_epsilon_greedy(self, active: list[DCOSlot]) -> CreativeCombination:
        # 衰减探索率
        current_eps = self.epsilon * (self.explore_decay ** self.total_rounds)

        if random.random() < current_eps:
            return random.choice(active).combo

        best = max(active, key=lambda s: s.combo.ctr)
        return best.combo

    def _select_thompson(self, active: list[DCOSlot]) -> CreativeCombination:
        samples = [(s, s.thompson_sample()) for s in active]
        best = max(samples, key=lambda x: x[1])
        return best[0].combo

    def _select_ucb(self, active: list[DCOSlot]) -> CreativeCombination:
        """UCB1"""
        best_slot = None
        best_score = -float("inf")
        for s in active:
            if s.combo.impressions == 0:
                return s.combo
            ucb = s.combo.ctr + math.sqrt(2 * math.log(self.total_rounds) / s.combo.impressions)
            if ucb > best_score:
                best_score = ucb
                best_slot = s
        return best_slot.combo

    def _select_contextual(self, active: list[DCOSlot], context: dict | None) -> CreativeCombination:
        """上下文Bandit：根据用户特征加权选择"""
        if not context:
            return self._select_thompson(active)

        scores = []
        for s in active:
            score = s.combo.ctr
            # 简单的上下文加权（实际应用中可用LR模型）
            if "age" in context:
                age = context["age"]
                if age < 25 and "年轻" in str(s.combo.components.values()):
                    score *= 1.2
            scores.append((s, score))

        return max(scores, key=lambda x: x[1])[0].combo

    def update(self, combo_id: str, clicks: int, impressions: int) -> None:
        """更新组合数据"""
        slot = self.slots.get(combo_id)
        if slot:
            slot.update(clicks, impressions)

    def eliminate_underperformers(self) -> list[str]:
        """淘汰表现差的组合"""
        active = [s for s in self.slots.values() if s.combo.is_active and s.combo.impressions >= self.min_impressions]
        if not active:
            return []

        active.sort(key=lambda s: s.combo.ctr)
        eliminate_count = max(1, int(len(active) * self.elimination_ratio))
        eliminated = []

        for s in active[:eliminate_count]:
            s.combo.is_active = False
            eliminated.append(s.combo.combo_id)

        logger.info("Eliminated %d underperforming combinations", len(eliminated))
        return eliminated

    def get_top_n(self, n: int = 10) -> list[CreativeCombination]:
        """获取TopN组合"""
        active = [s for s in self.slots.values() if s.combo.is_active]
        active.sort(key=lambda s: s.combo.ctr, reverse=True)
        return [s.combo for s in active[:n]]
