"""
src/training/lightning_module.py
----------------------------------
Lightning LightningModule wrapping MultimodalClassifier.

Handles:
  - Two-phase fine-tuning (freeze backbones → unfreeze at configured epoch)
  - AdamW + cosine annealing with linear warmup
  - CrossEntropy loss with class weights + label smoothing
  - Metrics: accuracy, macro F1, macro precision, macro recall, macro AUROC
    logged as val/auroc, val/f1, etc. (Lightning convention with slash)
  - Gradient clipping and mixed precision delegated to the Lightning Trainer
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
from lightning import LightningModule
from omegaconf import DictConfig
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    MulticlassAUROC,
    MulticlassAccuracy,
    MulticlassF1Score,
    MulticlassPrecision,
    MulticlassRecall,
)

from src.models.multimodal_classifier import MultimodalClassifier

log = logging.getLogger(__name__)


class MultimodalLightningModule(LightningModule):
    """
    LightningModule for the multimodal skin lesion classifier.

    Args:
        cfg:          Hydra DictConfig — reads train, model, data, fusion keys.
        class_weights: (num_classes,) float32 tensor from DataModule.class_weights.
                       Pass None to use uniform weights.
    """

    def __init__(self, cfg: DictConfig, class_weights: torch.Tensor | None = None) -> None:
        super().__init__()
        # Exclude cfg (DictConfig) and class_weights (tensor) from checkpoint
        # serialization — DictConfig is rejected by PyTorch 2.6 weights_only loader.
        # cfg is stored as self.cfg; class_weights are re-passed at load time.
        self.save_hyperparameters(ignore=["cfg", "class_weights"])
        self.cfg = cfg

        # ── Model ─────────────────────────────────────────────────────────────
        self.model = MultimodalClassifier(cfg)

        # ── Loss ──────────────────────────────────────────────────────────────
        self.criterion = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=cfg.train.loss.label_smoothing,
        )

        # ── Metrics ───────────────────────────────────────────────────────────
        num_classes: int = len(cfg.data.class_names)
        metrics = MetricCollection({
            "accuracy": MulticlassAccuracy(num_classes=num_classes, average="macro"),
            "f1":       MulticlassF1Score(num_classes=num_classes, average="macro"),
            "precision":MulticlassPrecision(num_classes=num_classes, average="macro"),
            "recall":   MulticlassRecall(num_classes=num_classes, average="macro"),
            "auroc":    MulticlassAUROC(num_classes=num_classes, average="macro"),
        })
        # Separate clones for train / val / test to avoid state bleed
        self.train_metrics = metrics.clone(prefix="train/")
        self.val_metrics   = metrics.clone(prefix="val/")
        self.test_metrics  = metrics.clone(prefix="test/")

        self._freeze_epochs: int = cfg.model.freeze_backbone_epochs

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(self, batch: dict) -> torch.Tensor:
        note = batch["note"]
        return self.model(
            image=batch["image"],
            input_ids=note["input_ids"],
            attention_mask=note["attention_mask"],
            metadata=batch["metadata"],
        )

    # ── Training steps ────────────────────────────────────────────────────────

    def on_train_epoch_start(self) -> None:
        """Switch from phase 1 (frozen) to phase 2 (full fine-tune)."""
        if self.current_epoch == 0:
            log.info(
                "Phase 1: freezing vision + BERT backbones for %d epochs.",
                self._freeze_epochs,
            )
            self.model.freeze_backbones()
        elif self.current_epoch == self._freeze_epochs:
            log.info("Phase 2: unfreezing all weights for full fine-tuning.")
            self.model.unfreeze_backbones()

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        logits = self(batch)
        labels = batch["label"]
        loss = self.criterion(logits, labels)

        preds = logits.softmax(dim=-1)
        self.train_metrics.update(preds, labels)

        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def on_train_epoch_end(self) -> None:
        self.log_dict(self.train_metrics.compute(), on_epoch=True)
        self.train_metrics.reset()

    # ── Validation ────────────────────────────────────────────────────────────

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        logits = self(batch)
        labels = batch["label"]
        loss = self.criterion(logits, labels)

        preds = logits.softmax(dim=-1)
        self.val_metrics.update(preds, labels)

        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True)

    def on_validation_epoch_end(self) -> None:
        self.log_dict(self.val_metrics.compute(), on_epoch=True, prog_bar=True)
        self.val_metrics.reset()

    # ── Test ──────────────────────────────────────────────────────────────────

    def test_step(self, batch: dict, batch_idx: int) -> None:
        logits = self(batch)
        labels = batch["label"]
        preds = logits.softmax(dim=-1)
        self.test_metrics.update(preds, labels)

    def on_test_epoch_end(self) -> None:
        self.log_dict(self.test_metrics.compute())
        self.test_metrics.reset()

    # ── Optimiser + scheduler ─────────────────────────────────────────────────

    def configure_optimizers(self):
        """
        Two parameter groups:
          - Pretrained backbones (vision + BERT): base LR — fine-tuned gently
          - Everything else (projections, fusion, head): base LR × 10
            (higher LR for randomly-initialised layers)

        Schedule: linear warmup for warmup_steps steps, then cosine annealing.
        This is the standard recipe for fine-tuning large pretrained models.
        """
        lr: float = self.cfg.train.optimizer.lr
        wd: float = self.cfg.train.optimizer.weight_decay

        backbone_params = self.model.get_backbone_params()
        head_params     = self.model.get_head_params()

        # Collect param ids to detect any uncovered parameters
        covered = {id(p) for p in backbone_params + head_params}
        uncovered = [p for p in self.model.parameters() if id(p) not in covered]
        if uncovered:
            log.warning(
                "%d parameters not in any optimizer group — adding to head group.",
                len(uncovered),
            )
            head_params = head_params + uncovered

        optimizer = AdamW(
            [
                {"params": backbone_params, "lr": lr},
                {"params": head_params,     "lr": lr * 10},
            ],
            weight_decay=wd,
            betas=tuple(self.cfg.train.optimizer.betas),
        )

        # Linear warmup
        warmup_steps: int = self.cfg.train.scheduler.warmup_steps
        warmup = LinearLR(
            optimizer,
            start_factor=1e-3,
            end_factor=1.0,
            total_iters=warmup_steps,
        )

        # Cosine annealing after warmup
        total_steps: int = self.cfg.train.scheduler.T_max
        cosine = CosineAnnealingLR(
            optimizer,
            T_max=total_steps - warmup_steps,
            eta_min=1e-7,
        )

        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_steps],
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval":  "step",   # step every batch, not every epoch
                "frequency": 1,
            },
        }
