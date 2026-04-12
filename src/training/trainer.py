"""
src/training/trainer.py
------------------------
Trainer class encapsulating the train and validation loops.
Handles: mixed precision (AMP), gradient clipping, early stopping,
and per-class AUC computation.
"""

import logging
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig
from sklearn.metrics import roc_auc_score
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from src.models.classifier import SkinLesionClassifier

log = logging.getLogger(__name__)


class Trainer:
    def __init__(
        self,
        model: SkinLesionClassifier,
        criterion: nn.Module,
        device: torch.device,
        cfg: DictConfig,
        class_names: list[str],
    ) -> None:
        self.model = model
        self.criterion = criterion
        self.device = device
        self.cfg = cfg
        self.class_names = class_names
        self.num_classes = len(class_names)

        # Mixed precision scaler
        self.scaler = GradScaler(enabled=cfg.training.use_amp)

        # Early stopping state
        self._best_metric = 0.0
        self._epochs_without_improvement = 0
        self._patience = cfg.training.early_stopping_patience

    def train_epoch(
        self,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        epoch: int,
    ) -> dict[str, float]:
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for batch_idx, (images, labels) in enumerate(loader):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            optimizer.zero_grad()

            # Mixed precision forward pass
            with autocast(enabled=self.cfg.training.use_amp):
                logits = self.model(images)
                loss = self.criterion(logits, labels)

            # Scaled backward pass
            self.scaler.scale(loss).backward()

            # Gradient clipping — prevents exploding gradients
            self.scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=self.cfg.training.grad_clip_norm,
            )

            self.scaler.step(optimizer)
            self.scaler.update()

            total_loss += loss.item()
            n_batches += 1

            if batch_idx % self.cfg.training.log_interval == 0:
                log.debug(
                    f"  Epoch {epoch} batch {batch_idx}/{len(loader)} "
                    f"loss={loss.item():.4f}"
                )

        return {"loss": total_loss / n_batches}

    @torch.no_grad()
    def val_epoch(
        self,
        loader: DataLoader,
        epoch: int,
    ) -> dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        n_batches = 0
        all_probs: list[np.ndarray] = []
        all_labels: list[np.ndarray] = []

        for images, labels in loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            with autocast(enabled=self.cfg.training.use_amp):
                logits = self.model(images)
                loss = self.criterion(logits, labels)

            probs = torch.softmax(logits, dim=-1)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

            total_loss += loss.item()
            n_batches += 1

        probs_np = np.concatenate(all_probs, axis=0)   # (N, C)
        labels_np = np.concatenate(all_labels, axis=0)  # (N,)

        metrics = self._compute_metrics(probs_np, labels_np, total_loss / n_batches)

        # Update early stopping state
        current_metric = metrics["auc_weighted"]
        if current_metric > self._best_metric:
            self._best_metric = current_metric
            self._epochs_without_improvement = 0
        else:
            self._epochs_without_improvement += 1

        return metrics

    def _compute_metrics(
        self,
        probs: np.ndarray,
        labels: np.ndarray,
        loss: float,
    ) -> dict[str, float]:
        metrics: dict[str, float] = {"loss": loss}

        # Per-class AUC (one-vs-rest)
        auc_scores = []
        for class_idx, class_name in enumerate(self.class_names):
            binary_labels = (labels == class_idx).astype(int)
            class_probs = probs[:, class_idx]

            # Skip if only one class present in this batch (rare but possible)
            if binary_labels.sum() == 0 or binary_labels.sum() == len(binary_labels):
                continue

            auc = roc_auc_score(binary_labels, class_probs)
            metrics[f"auc_{class_name}"] = auc
            auc_scores.append(auc)

        # Weighted average AUC (primary metric)
        if auc_scores:
            metrics["auc_weighted"] = float(np.mean(auc_scores))

        # Balanced accuracy
        preds = probs.argmax(axis=1)
        per_class_acc = []
        for c in range(self.num_classes):
            mask = labels == c
            if mask.sum() > 0:
                per_class_acc.append((preds[mask] == c).mean())
        metrics["balanced_accuracy"] = float(np.mean(per_class_acc))

        return metrics

    def early_stopping_triggered(self) -> bool:
        return self._epochs_without_improvement >= self._patience
