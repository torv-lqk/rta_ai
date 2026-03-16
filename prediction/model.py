# -*- coding: utf-8 -*-
"""素材效果预估模型 - MMoE多任务架构"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class Expert(nn.Module):
    """专家网络"""

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Gate(nn.Module):
    """门控网络"""

    def __init__(self, input_dim: int, num_experts: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, num_experts),
            nn.Softmax(dim=-1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MMoETower(nn.Module):
    """任务塔"""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MMoEPredictor(nn.Module):
    """MMoE多任务预估模型

    多个专家网络 + 门控机制 + 多个任务塔。
    任务：CTR预估、CVR预估、完播率预估
    """

    def __init__(
        self,
        input_dim: int,
        num_experts: int = 4,
        expert_hidden_dim: int = 128,
        tower_hidden_dim: int = 64,
        num_tasks: int = 3,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.num_tasks = num_tasks

        # 专家网络
        self.experts = nn.ModuleList([
            Expert(input_dim, expert_hidden_dim) for _ in range(num_experts)
        ])

        # 门控网络（每个任务一个）
        self.gates = nn.ModuleList([
            Gate(input_dim, num_experts) for _ in range(num_tasks)
        ])

        # 任务塔
        self.towers = nn.ModuleList([
            MMoETower(expert_hidden_dim, tower_hidden_dim, 1) for _ in range(num_tasks)
        ])

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """前向传播

        Returns:
            list of task outputs [ctr_logits, cvr_logits, completion_logits]
        """
        # 专家输出
        expert_outputs = torch.stack([e(x) for e in self.experts], dim=1)  # (B, E, D)

        # 门控加权
        task_outputs = []
        for i in range(self.num_tasks):
            gate_weights = self.gates[i](x)  # (B, E)
            gate_weights = gate_weights.unsqueeze(-1)  # (B, E, 1)
            weighted = torch.sum(expert_outputs * gate_weights, dim=1)  # (B, D)
            task_outputs.append(self.towers[i](weighted))  # (B, 1)

        return task_outputs

    def predict(self, x: torch.Tensor) -> dict[str, float]:
        """预测单条样本"""
        self.eval()
        with torch.no_grad():
            if x.dim() == 1:
                x = x.unsqueeze(0)
            outputs = self.forward(x)
            return {
                "ctr": torch.sigmoid(outputs[0]).item(),
                "cvr": torch.sigmoid(outputs[1]).item(),
                "completion_rate": torch.sigmoid(outputs[2]).item(),
            }

    def predict_batch(self, x: torch.Tensor) -> dict[str, np.ndarray]:
        """批量预测"""
        self.eval()
        with torch.no_grad():
            outputs = self.forward(x)
            return {
                "ctr": torch.sigmoid(outputs[0]).cpu().numpy().flatten(),
                "cvr": torch.sigmoid(outputs[1]).cpu().numpy().flatten(),
                "completion_rate": torch.sigmoid(outputs[2]).cpu().numpy().flatten(),
            }

    def get_composite_score(self, x: torch.Tensor, weights: dict | None = None) -> np.ndarray:
        """计算综合得分"""
        w = weights or {"ctr": 0.4, "cvr": 0.4, "completion_rate": 0.2}
        preds = self.predict_batch(x)
        score = (
            w["ctr"] * preds["ctr"] +
            w["cvr"] * preds["cvr"] +
            w["completion_rate"] * preds["completion_rate"]
        )
        return score

    def save(self, path: str) -> None:
        torch.save({
            "model_state_dict": self.state_dict(),
            "config": {
                "num_experts": self.num_experts,
                "num_tasks": self.num_tasks,
            },
        }, path)
        logger.info("Model saved to %s", path)

    @classmethod
    def load(cls, path: str, input_dim: int) -> MMoEPredictor:
        checkpoint = torch.load(path, map_location="cpu")
        config = checkpoint["config"]
        model = cls(
            input_dim=input_dim,
            num_experts=config["num_experts"],
            num_tasks=config["num_tasks"],
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        logger.info("Model loaded from %s", path)
        return model
