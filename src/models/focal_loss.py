"""
src/models/focal_loss.py
-------------------------
Focal Loss for multi-class classification.

Originally proposed in "Focal Loss for Dense Object Detection" (Lin et al., 2017)
for class imbalance in object detection. Works equally well for imbalanced
image classification — exactly our use case.

Key idea: down-weight the loss contribution from easy, well-classified
examples (the majority class) so the model focuses training on hard,
misclassified examples (the minority class — melanoma).

FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

- gamma=0 → standard cross-entropy
- gamma=2 (default) → well-classified examples contribute 100x less
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(
        self,
        gamma: float = 2.0,
        alpha: list[float] | None = None,
        reduction: str = "mean",
        num_classes: int = 7,
    ) -> None:
        """
        Args:
            gamma:       Focusing parameter. Higher = more focus on hard examples.
            alpha:       Per-class weight list of length num_classes.
                         If None, all classes weighted equally.
            reduction:   'mean' | 'sum' | 'none'
            num_classes: Number of output classes.
        """
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction

        if alpha is not None:
            self.register_buffer(
                "alpha", torch.tensor(alpha, dtype=torch.float32)
            )
        else:
            self.register_buffer(
                "alpha", torch.ones(num_classes, dtype=torch.float32)
            )

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs:  Raw logits, shape (N, C)
            targets: Integer class labels, shape (N,)
        Returns:
            Scalar loss value.
        """
        # Convert logits to log-probabilities
        log_probs = F.log_softmax(inputs, dim=-1)
        probs = torch.exp(log_probs)

        # Gather the log-prob and prob for each sample's true class
        # Shape: (N,)
        log_pt = log_probs.gather(dim=1, index=targets.unsqueeze(1)).squeeze(1)
        pt = probs.gather(dim=1, index=targets.unsqueeze(1)).squeeze(1)

        # Gather alpha weight for each sample's true class
        alpha_t = self.alpha[targets]  # type: ignore[index]

        # Focal weight: (1 - p_t)^gamma
        focal_weight = (1.0 - pt) ** self.gamma

        # Focal loss per sample
        loss = -alpha_t * focal_weight * log_pt

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


def build_focal_loss(
    gamma: float = 2.0,
    alpha: list[float] | None = None,
    num_classes: int = 7,
) -> FocalLoss:
    return FocalLoss(gamma=gamma, alpha=alpha, num_classes=num_classes)
