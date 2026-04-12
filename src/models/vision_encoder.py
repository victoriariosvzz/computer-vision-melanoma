"""
src/models/vision_encoder.py
-----------------------------
EfficientNet-B3 (or B4) vision encoder for the multimodal classifier.

Extracts the pretrained backbone from classifier.py, removes the original
classification head, and adds a projection head that maps the backbone's
feature dimension → embedding_dim (default 512) shared across all encoders.

Architecture:
    EfficientNet-B3 (timm, pretrained ImageNet)
        → global average pool  [built into timm with num_classes=0]
        → (B, 1536)
    Projection head:
        Dropout(0.3) → Linear(1536, embedding_dim) → LayerNorm → GELU
        → (B, embedding_dim)

Two-phase fine-tuning (same strategy as the original classifier.py):
    freeze_backbone() / unfreeze_backbone() called by the LightningModule.
"""

import timm
import torch
import torch.nn as nn


class VisionEncoder(nn.Module):
    """
    Pretrained EfficientNet backbone with a projection head.

    Args:
        backbone:      timm model name — "efficientnet_b3" or "efficientnet_b4".
        embedding_dim: Output dimension. Must match TextEncoder and MetadataEncoder.
        pretrained:    Load ImageNet weights (always True except unit tests).
        dropout:       Dropout rate applied before the projection linear layer.
    """

    def __init__(
        self,
        backbone: str = "efficientnet_b3",
        embedding_dim: int = 512,
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        # num_classes=0 removes the original classifier head and returns pooled
        # features directly. drop_rate applies stochastic depth inside the backbone.
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,
            drop_rate=dropout,
        )
        in_features: int = self.backbone.num_features  # 1536 for B3, 1792 for B4

        # Projection: maps backbone dim → shared embedding_dim
        self.projection = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
        )

        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) float32 — ImageNet-normalised dermoscopy image.
        Returns:
            (B, embedding_dim) float32
        """
        features = self.backbone(x)      # (B, in_features)
        return self.projection(features) # (B, embedding_dim)

    def freeze_backbone(self) -> None:
        """Phase 1: freeze backbone weights, keep projection head trainable."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.projection.parameters():
            param.requires_grad = True

    def unfreeze_backbone(self) -> None:
        """Phase 2: unfreeze all weights for full fine-tuning at low LR."""
        for param in self.parameters():
            param.requires_grad = True

    def get_backbone_params(self) -> list[nn.Parameter]:
        return list(self.backbone.parameters())

    def get_projection_params(self) -> list[nn.Parameter]:
        return list(self.projection.parameters())
