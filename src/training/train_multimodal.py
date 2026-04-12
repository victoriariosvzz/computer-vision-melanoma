"""
src/training/train_multimodal.py
----------------------------------
Lightning + Hydra entry point for the multimodal classifier.

The original src/training/train.py (unimodal) remains intact until this
training loop is verified working on the dev subset.

Usage:
    # Dev smoke test (fast — use dev images and 2 epochs)
    python src/training/train_multimodal.py \
        train.trainer.max_epochs=2 \
        data.batch_size=4 \
        data.num_workers=0

    # Full training
    python src/training/train_multimodal.py

    # Override any config value from CLI (Hydra convention)
    python src/training/train_multimodal.py train.optimizer.lr=3e-5

Outputs:
    outputs/checkpoints/   — top-k Lightning checkpoints
    outputs/mlruns/        — MLflow experiment logs
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path when run directly
root = Path(__file__).parent.parent.parent.resolve()
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import hydra
import mlflow
from hydra.utils import get_original_cwd
from lightning import Trainer, seed_everything
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
    RichProgressBar,
)
from lightning.pytorch.loggers import MLFlowLogger
from omegaconf import DictConfig, OmegaConf

from src.data.datamodule import SkinLesionDataModule
from src.training.lightning_module import MultimodalLightningModule

log = logging.getLogger(__name__)


@hydra.main(config_path="../../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    seed_everything(cfg.seed, workers=True)

    log.info("Config:\n%s", OmegaConf.to_yaml(cfg, resolve=True))

    # Resolve all relative paths to absolute anchored at the project root.
    # Required because Hydra changes cwd to its timestamped output directory.
    project_root = Path(get_original_cwd())
    OmegaConf.update(cfg, "paths.data_dir",       str(project_root / cfg.paths.data_dir))
    OmegaConf.update(cfg, "paths.output_dir",     str(project_root / cfg.paths.output_dir))
    OmegaConf.update(cfg, "paths.checkpoint_dir", str(project_root / cfg.paths.checkpoint_dir))

    # ── DataModule ────────────────────────────────────────────────────────────
    dm = SkinLesionDataModule(cfg)
    dm.setup("fit")

    if len(dm.train_dataset) == 0:
        raise RuntimeError(
            "Training dataset contains 0 samples. "
            "Did you download images and run src/data/prepare.py?"
        )

    # ── Model ─────────────────────────────────────────────────────────────────
    class_weights = (
        dm.class_weights.to("cpu")   # Lightning moves to device automatically
        if cfg.train.loss.use_class_weights
        else None
    )
    module = MultimodalLightningModule(cfg, class_weights=class_weights)

    # ── Callbacks ─────────────────────────────────────────────────────────────
    checkpoint_dir = Path(cfg.paths.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        ModelCheckpoint(
            dirpath=checkpoint_dir,
            monitor=cfg.train.checkpoint.monitor,   # "val_weighted_auc"
            mode=cfg.train.checkpoint.mode,          # "max"
            save_top_k=cfg.train.checkpoint.save_top_k,
            filename=cfg.train.checkpoint.filename,
            verbose=True,
        ),
        EarlyStopping(
            monitor="val/auroc",                     # Lightning slash convention
            patience=cfg.train.early_stopping.patience,
            mode="max",
            verbose=True,
        ),
        LearningRateMonitor(logging_interval="step"),
        RichProgressBar(),
    ]

    # ── Logger ────────────────────────────────────────────────────────────────
    # Hydra changes cwd to its output dir, so resolve the tracking URI to an
    # absolute path anchored at the original project root.
    tracking_uri = str(Path(get_original_cwd()) / cfg.mlflow.tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)

    mlflow_logger = MLFlowLogger(
        experiment_name=cfg.mlflow.experiment_name,
        tracking_uri=tracking_uri,
        run_name=cfg.mlflow.run_name,
        tags=OmegaConf.to_container(cfg.mlflow.tags, resolve=True),  # type: ignore
        log_model=cfg.train.logging.log_model,
    )

    # Log full resolved config as MLflow params
    flat_cfg = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    mlflow_logger.log_hyperparams(flat_cfg)  # type: ignore

    # ── Trainer ───────────────────────────────────────────────────────────────
    trainer = Trainer(
        max_epochs=cfg.train.trainer.max_epochs,
        accelerator=cfg.train.trainer.accelerator,
        devices=cfg.train.trainer.devices,
        strategy=cfg.train.trainer.strategy,
        precision=cfg.train.trainer.precision,
        gradient_clip_val=cfg.train.trainer.gradient_clip_val,
        accumulate_grad_batches=cfg.train.trainer.accumulate_grad_batches,
        enable_checkpointing=cfg.train.trainer.enable_checkpointing,
        enable_progress_bar=cfg.train.trainer.enable_progress_bar,
        enable_model_summary=cfg.train.trainer.enable_model_summary,
        log_every_n_steps=cfg.train.trainer.log_every_n_steps,
        callbacks=callbacks,
        logger=mlflow_logger,
        deterministic=True,
    )

    # ── Train ─────────────────────────────────────────────────────────────────
    log.info("Starting training.")
    trainer.fit(module, datamodule=dm)

    # ── Test on best checkpoint ───────────────────────────────────────────────
    log.info("Running test set evaluation on best checkpoint.")
    trainer.test(module, datamodule=dm, ckpt_path="best")

    # ── Register best model in MLflow ─────────────────────────────────────────
    # Log the Lightning checkpoint as an artifact rather than pickling the full
    # model object — HuggingFace BERT contains ContextVars that cloudpickle
    # cannot serialize. The checkpoint holds the full state dict and is the
    # correct artifact for downstream inference and registration.
    best_ckpt = trainer.checkpoint_callback.best_model_path  # type: ignore
    log.info("Best checkpoint: %s", best_ckpt)

    if best_ckpt:
        with mlflow.start_run(run_id=mlflow_logger.run_id):
            mlflow.log_artifact(best_ckpt, artifact_path="checkpoints")
            log.info("Best checkpoint logged to MLflow artifacts.")
    else:
        log.warning("No best checkpoint found — skipping MLflow artifact logging.")

    log.info("Training complete.")


if __name__ == "__main__":
    main()
