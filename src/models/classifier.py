"""
src/models/classifier.py
-------------------------
EfficientNet-B4 backbone for 7-class skin lesion classification.

Uses timm (PyTorch Image Models) — the industry-standard library for
pretrained CV models. Don't load EfficientNet via torchvision.

Two-phase fine-tuning strategy:
  Phase 1 (epochs 1-N): Backbone frozen, train classification head only.
    → Fast convergence, prevents catastrophic forgetting of ImageNet features.
  Phase 2 (epochs N+1 onwards): Unfreeze entire network, fine-tune at low LR.
    → Allows backbone features to adapt to dermoscopy image domain.
"""

import timm
import torch
import torch.nn as nn


class SkinLesionClassifier(nn.Module):
    def __init__(
        self,
        backbone: str = "efficientnet_b4",
        num_classes: int = 7,
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        # Load pretrained EfficientNet-B4 via timm
        # num_classes=0 removes the default head → we add our own
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,   # removes original classifier head
            drop_rate=dropout,
        )

        # Get the feature dimension from the backbone
        in_features = self.backbone.num_features

        # Custom classification head with dropout for regularization
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)   # (N, in_features)
        logits = self.head(features)  # (N, num_classes)
        return logits

    def freeze_backbone(self) -> None:
        """Phase 1: freeze backbone, train head only."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.head.parameters():
            param.requires_grad = True

    def unfreeze_backbone(self) -> None:
        """Phase 2: unfreeze entire network for full fine-tuning."""
        for param in self.parameters():
            param.requires_grad = True

    def get_backbone_params(self) -> list:
        return list(self.backbone.parameters())

    def get_head_params(self) -> list:
        return list(self.head.parameters())

    def enable_dropout(self) -> None:
        """
        Enable dropout at inference time for MC Dropout uncertainty estimation.
        Call model.eval() first, then this method to keep dropout active.
        """
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.train()
