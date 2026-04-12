"""
src/training/train.py
----------------------
Main training entry point. Hydra manages configuration.
MLflow tracks experiments and registers the best model.

Usage:
    python src/training/train.py
    python src/training/train.py training.lr=1e-4
    python src/training/train.py model.dropout=0.4 training.epochs=30
"""

import json
import logging
import random
from pathlib import Path

# ensure project root is on sys.path when the script is executed directly
import sys
# compute absolute path to the workspace root (three levels up from this file)
root = Path(__file__).parent.parent.parent.resolve()
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import hydra
import mlflow
import mlflow.pytorch
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from src.data.augmentations import get_train_transforms, get_val_transforms
from src.data.dataset import SkinLesionDataset, build_weighted_sampler
from src.models.classifier import SkinLesionClassifier
from src.models.focal_loss import build_focal_loss
from src.training.trainer import Trainer

log = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@hydra.main(config_path="../../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    set_seed(cfg.seed)

    # ── Device ────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Using device: {device}")

    # ── Data ──────────────────────────────────────────────────────────────────
    data_dir = Path(cfg.paths.data_dir)

    train_dataset = SkinLesionDataset(
        csv_path=data_dir / "train.csv",
        transforms=get_train_transforms(cfg.data.img_size),
    )
    val_dataset = SkinLesionDataset(
        csv_path=data_dir / "val.csv",
        transforms=get_val_transforms(cfg.data.img_size),
    )

    # fail fast if there is no data (common during dev subset development)
    if len(train_dataset) == 0:
        raise RuntimeError(
            "Training dataset contains 0 samples. "
            "Did you download any images?"
        )

    # WeightedRandomSampler for class-balanced batches
    sampler = build_weighted_sampler(train_dataset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.data.batch_size,
        sampler=sampler,           # sampler replaces shuffle=True
        num_workers=cfg.data.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.data.batch_size * 2,   # larger batch OK for val (no gradients)
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
    )
    log.info(
        f"Data loaded — train: {len(train_dataset)}, val: {len(val_dataset)}"
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = SkinLesionClassifier(
        backbone=cfg.model.backbone,
        num_classes=cfg.model.num_classes,
        pretrained=cfg.model.pretrained,
        dropout=cfg.model.dropout,
    ).to(device)

    # ── Loss ──────────────────────────────────────────────────────────────────
    # Load class weights computed during data preparation
    weights_path = data_dir / "class_weights.json"
    alpha: list[float] | None = None
    if weights_path.exists() and cfg.loss.alpha is None:
        with open(weights_path) as f:
            weights_dict = json.load(f)
        # Normalize weights so they sum to num_classes
        raw = [weights_dict[str(i)] for i in range(cfg.model.num_classes)]
        total = sum(raw)
        alpha = [w * cfg.model.num_classes / total for w in raw]
        log.info(f"Using class weights from {weights_path}")

    criterion = build_focal_loss(
        gamma=cfg.loss.gamma,
        alpha=alpha,
        num_classes=cfg.model.num_classes,
    )

    # ── Optimizer ─────────────────────────────────────────────────────────────
    # Phase 1: head only optimizer (backbone frozen)
    head_optimizer = torch.optim.AdamW(
        model.get_head_params(),
        lr=cfg.training.lr * cfg.model.head_lr_multiplier,
        weight_decay=cfg.training.weight_decay,
    )

    # Phase 2: full network optimizer (lower LR for backbone)
    full_optimizer = torch.optim.AdamW([
        {"params": model.get_backbone_params(), "lr": cfg.training.lr},
        {"params": model.get_head_params(), "lr": cfg.training.lr * 5},
    ], weight_decay=cfg.training.weight_decay)

    # ── Scheduler ─────────────────────────────────────────────────────────────
    # Cosine annealing over the full-network training phase
    n_full_epochs = cfg.training.epochs - cfg.model.freeze_backbone_epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        full_optimizer,
        T_max=n_full_epochs,
        eta_min=cfg.training.eta_min,
    )

    # ── MLflow ────────────────────────────────────────────────────────────────
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)

    with mlflow.start_run(run_name=cfg.mlflow.run_name):
        # Log full config as params
        mlflow.log_params(OmegaConf.to_container(cfg, resolve=True))  # type: ignore

        # ── Training ──────────────────────────────────────────────────────────
        trainer = Trainer(
            model=model,
            criterion=criterion,
            device=device,
            cfg=cfg,
            class_names=cfg.data.class_names,
        )

        log.info(f"Phase 1: Freezing backbone for {cfg.model.freeze_backbone_epochs} epochs.")
        model.freeze_backbone()

        best_val_auc = 0.0
        best_model_path = Path(cfg.paths.checkpoint_dir) / "best_model.pt"
        best_model_path.parent.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, cfg.training.epochs + 1):

            # Switch from phase 1 to phase 2
            if epoch == cfg.model.freeze_backbone_epochs + 1:
                log.info("Phase 2: Unfreezing backbone for full fine-tuning.")
                model.unfreeze_backbone()

            optimizer = (
                head_optimizer
                if epoch <= cfg.model.freeze_backbone_epochs
                else full_optimizer
            )

            # Train one epoch
            train_metrics = trainer.train_epoch(train_loader, optimizer, epoch)

            # Validate
            val_metrics = trainer.val_epoch(val_loader, epoch)

            # Step scheduler (only in phase 2)
            if epoch > cfg.model.freeze_backbone_epochs:
                scheduler.step()

            # Log to MLflow
            all_metrics = {
                **{f"train_{k}": v for k, v in train_metrics.items()},
                **{f"val_{k}": v for k, v in val_metrics.items()},
                "lr": optimizer.param_groups[0]["lr"],
            }
            mlflow.log_metrics(all_metrics, step=epoch)

            log.info(
                f"Epoch {epoch:03d} — "
                f"train_loss={train_metrics['loss']:.4f}  "
                f"val_auc={val_metrics['auc_weighted']:.4f}"
            )

            # Checkpoint best model
            if val_metrics["auc_weighted"] > best_val_auc:
                best_val_auc = val_metrics["auc_weighted"]
                torch.save(model.state_dict(), best_model_path)
                log.info(f"  ✓ New best val AUC: {best_val_auc:.4f} — checkpoint saved.")

            # Early stopping
            if trainer.early_stopping_triggered():
                log.info(f"Early stopping triggered at epoch {epoch}.")
                break

        # ── Register best model in MLflow Model Registry ──────────────────────
        log.info("Registering best model in MLflow Model Registry...")
        model.load_state_dict(torch.load(best_model_path))

        mlflow.pytorch.log_model(
            pytorch_model=model,
            artifact_path="model",
            registered_model_name="dermascan",
        )

        mlflow.log_metric("best_val_auc", best_val_auc)
        log.info(f"Training complete. Best val AUC: {best_val_auc:.4f}")

        # Promote to Staging in the Model Registry
        # (manual promotion to Production via scripts/register_model.py)
        client = mlflow.tracking.MlflowClient()
        latest = client.get_latest_versions("dermascan", stages=["None"])
        if latest:
            client.transition_model_version_stage(
                name="dermascan",
                version=latest[0].version,
                stage="Staging",
            )
            log.info(f"Model version {latest[0].version} promoted to Staging.")


if __name__ == "__main__":
    main()
