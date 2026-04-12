"""
src/models/multimodal_classifier.py
-------------------------------------
Full multimodal classifier assembling all four components:

    VisionEncoder   (EfficientNet-B3)
    TextEncoder     (BioClinicalBERT)
    MetadataEncoder (MLP)
        → CrossAttentionFusion
        → ClassificationHead
        → (B, num_classes) logits

This module is a plain nn.Module — the Lightning training loop lives in
src/training/lightning_module.py and wraps this class.

Forward input (dict, matching SkinLesionDataset output):
    image     (B, 3, H, W)      float32
    note      {input_ids, attention_mask}  each (B, L) int64
    metadata  (B, 3)            float32

Forward output:
    logits    (B, num_classes)  float32
"""

import torch
import torch.nn as nn
from omegaconf import DictConfig

from src.models.fusion import CrossAttentionFusion
from src.models.metadata_encoder import MetadataEncoder
from src.models.text_encoder import TextEncoder
from src.models.vision_encoder import VisionEncoder


class MultimodalClassifier(nn.Module):
    """
    Multimodal skin lesion classifier fusing image, text, and metadata.

    All encoders project to the same `embedding_dim` before fusion — this
    is enforced at construction time and should always be read from config
    rather than hardcoded.

    Args:
        cfg: Hydra DictConfig. Reads from:
               cfg.model.{backbone, pretrained, dropout}
               cfg.train.embedding_dim
               cfg.fusion.{num_heads, num_layers, dropout}
               cfg.data.{class_names}
               cfg.data.text.tokenizer_name  (passed through to TextEncoder)
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()

        embedding_dim: int = cfg.train.embedding_dim
        num_classes: int = len(cfg.data.class_names)

        self.vision_encoder = VisionEncoder(
            backbone=cfg.model.backbone,
            embedding_dim=embedding_dim,
            pretrained=cfg.model.pretrained,
            dropout=cfg.model.dropout,
        )

        self.text_encoder = TextEncoder(
            model_name=cfg.data.text.tokenizer_name,
            embedding_dim=embedding_dim,
        )

        self.metadata_encoder = MetadataEncoder(
            input_dim=3,
            embedding_dim=embedding_dim,
        )

        self.fusion = CrossAttentionFusion(
            embedding_dim=embedding_dim,
            num_heads=cfg.fusion.num_heads,
            num_layers=cfg.fusion.num_layers,
            dropout=cfg.fusion.dropout,
        )

        # Classification head
        self.head = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_classes),
        )

        self.embedding_dim = embedding_dim
        self.num_classes = num_classes

    def forward(
        self,
        image: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        metadata: torch.Tensor,
        return_attentions: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        """
        Args:
            image:          (B, 3, H, W) float32
            input_ids:      (B, L) int64
            attention_mask: (B, L) int64
            metadata:       (B, 3) float32
            return_attentions: If True, return logits + attention dicts for
                               explainability (text last-layer, fusion per-layer).
        Returns:
            logits: (B, num_classes) float32
            attentions (optional): dict with keys "text" and "fusion"
        """
        if return_attentions:
            image_emb = self.vision_encoder(image)
            text_emb, text_attentions = self.text_encoder(
                input_ids, attention_mask, return_attentions=True
            )
            metadata_emb = self.metadata_encoder(metadata)
            fused, fusion_attentions = self.fusion(
                image_emb, text_emb, metadata_emb, return_attentions=True
            )
            logits = self.head(fused)
            return logits, {
                "text":   text_attentions,
                "fusion": fusion_attentions,
            }

        image_emb    = self.vision_encoder(image)
        text_emb     = self.text_encoder(input_ids, attention_mask)
        metadata_emb = self.metadata_encoder(metadata)
        fused        = self.fusion(image_emb, text_emb, metadata_emb)
        return self.head(fused)

    # ── Fine-tuning phase helpers ─────────────────────────────────────────────

    def freeze_backbones(self) -> None:
        """
        Phase 1: freeze vision backbone and BERT weights.
        Only projection heads, fusion, and classification head are trained.
        Prevents catastrophic forgetting of ImageNet / MIMIC-III pretraining.
        """
        self.vision_encoder.freeze_backbone()
        self.text_encoder.freeze()

    def unfreeze_backbones(self) -> None:
        """Phase 2: unfreeze all weights for full fine-tuning at low LR."""
        self.vision_encoder.unfreeze_backbone()
        self.text_encoder.unfreeze()

    def get_backbone_params(self) -> list[nn.Parameter]:
        """Parameters that should receive a lower LR in phase 2."""
        return (
            self.vision_encoder.get_backbone_params()
            + self.text_encoder.get_bert_params()
        )

    def get_head_params(self) -> list[nn.Parameter]:
        """Parameters trained at full LR in both phases."""
        return (
            self.vision_encoder.get_projection_params()
            + self.text_encoder.get_projection_params()
            + list(self.metadata_encoder.parameters())
            + list(self.fusion.parameters())
            + list(self.head.parameters())
        )
