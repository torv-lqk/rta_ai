# -*- coding: utf-8 -*-
"""训练流水线"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from prediction.feature_extractor import FeatureExtractor
from prediction.model import MMoEPredictor

logger = logging.getLogger(__name__)


class CreativeDataset(Dataset):
    """素材数据集"""

    def __init__(
        self,
        features: np.ndarray,
        ctr_labels: np.ndarray,
        cvr_labels: np.ndarray,
        completion_labels: np.ndarray,
    ) -> None:
        self.features = torch.FloatTensor(features)
        self.ctr = torch.FloatTensor(ctr_labels)
        self.cvr = torch.FloatTensor(cvr_labels)
        self.completion = torch.FloatTensor(completion_labels)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int):
        return self.features[idx], (self.ctr[idx], self.cvr[idx], self.completion[idx])


@dataclass
class TrainConfig:
    input_dim: int = 800
    num_experts: int = 4
    expert_hidden: int = 128
    tower_hidden: int = 64
    learning_rate: float = 1e-3
    batch_size: int = 256
    epochs: int = 20
    val_ratio: float = 0.2
    early_stop_patience: int = 3
    model_save_path: str = "/models/mmoe_best.pt"


class TrainingPipeline:
    """训练流水线"""

    def __init__(self, config: TrainConfig | None = None) -> None:
        self.config = config or TrainConfig()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def train(
        self,
        features: np.ndarray,
        ctr_labels: np.ndarray,
        cvr_labels: np.ndarray,
        completion_labels: np.ndarray,
    ) -> dict:
        """执行训练"""
        logger.info("Starting training on %s, %d samples", self.device, len(features))

        # 划分训练/验证集
        n = len(features)
        val_size = int(n * self.config.val_ratio)
        indices = np.random.permutation(n)
        val_idx, train_idx = indices[:val_size], indices[val_size:]

        train_ds = CreativeDataset(
            features[train_idx], ctr_labels[train_idx],
            cvr_labels[train_idx], completion_labels[train_idx],
        )
        val_ds = CreativeDataset(
            features[val_idx], ctr_labels[val_idx],
            cvr_labels[val_idx], completion_labels[val_idx],
        )

        train_loader = DataLoader(train_ds, batch_size=self.config.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=self.config.batch_size)

        # 模型
        model = MMoEPredictor(
            input_dim=self.config.input_dim,
            num_experts=self.config.num_experts,
            expert_hidden_dim=self.config.expert_hidden,
            tower_hidden_dim=self.config.tower_hidden,
        ).to(self.device)

        optimizer = torch.optim.Adam(model.parameters(), lr=self.config.learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.config.epochs)

        best_val_loss = float("inf")
        patience_counter = 0
        history = {"train_loss": [], "val_loss": []}

        for epoch in range(self.config.epochs):
            # Train
            model.train()
            train_loss = self._train_epoch(model, train_loader, optimizer)
            scheduler.step()

            # Validate
            val_loss = self._validate(model, val_loader)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            logger.info("Epoch %d/%d - train_loss: %.4f - val_loss: %.4f",
                         epoch + 1, self.config.epochs, train_loss, val_loss)

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                Path(self.config.model_save_path).parent.mkdir(parents=True, exist_ok=True)
                model.save(self.config.model_save_path)
            else:
                patience_counter += 1
                if patience_counter >= self.config.early_stop_patience:
                    logger.info("Early stopping at epoch %d", epoch + 1)
                    break

        return {
            "best_val_loss": best_val_loss,
            "epochs_trained": len(history["train_loss"]),
            "history": history,
            "model_path": self.config.model_save_path,
        }

    def _train_epoch(self, model: MMoEPredictor, loader: DataLoader, optimizer) -> float:
        criterion = nn.BCEWithLogitsLoss()
        total_loss = 0
        count = 0

        for features, (ctr, cvr, completion) in loader:
            features = features.to(self.device)
            ctr, cvr, completion = ctr.to(self.device), cvr.to(self.device), completion.to(self.device)

            optimizer.zero_grad()
            outputs = model(features)

            loss = (
                criterion(outputs[0].squeeze(), ctr) +
                criterion(outputs[1].squeeze(), cvr) +
                criterion(outputs[2].squeeze(), completion)
            ) / 3

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item() * len(features)
            count += len(features)

        return total_loss / count

    @torch.no_grad()
    def _validate(self, model: MMoEPredictor, loader: DataLoader) -> float:
        model.eval()
        criterion = nn.BCEWithLogitsLoss()
        total_loss = 0
        count = 0

        for features, (ctr, cvr, completion) in loader:
            features = features.to(self.device)
            ctr, cvr, completion = ctr.to(self.device), cvr.to(self.device), completion.to(self.device)

            outputs = model(features)
            loss = (
                criterion(outputs[0].squeeze(), ctr) +
                criterion(outputs[1].squeeze(), cvr) +
                criterion(outputs[2].squeeze(), completion)
            ) / 3

            total_loss += loss.item() * len(features)
            count += len(features)

        return total_loss / count
