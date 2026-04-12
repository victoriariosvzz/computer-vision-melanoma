"""
src/inference/explainability.py
--------------------------------
Three explainability signals for the multimodal skin lesion classifier:

1. GradCAM — class-conditional heatmap over the dermoscopy image.
   Which spatial regions of the image drove the prediction?
   Uses pytorch-grad-cam targeting the last EfficientNet-B3 conv block.

2. Text attention — per-token importance from BioClinicalBERT.
   Which words in the clinical note were most attended to?
   Extracted from the last transformer layer, averaged across heads,
   then masked and normalised.

3. Modality attribution — relative contribution of image / text / metadata.
   Derived from the cross-attention fusion weights averaged across layers
   and heads. A lightweight structural proxy — not full SHAP.
   (Full SHAP on a 127M model is ~minutes per sample without a GPU.)

All three functions accept the model in eval mode and return numpy arrays
for easy downstream use (visualisation, API serialisation, logging).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.models.multimodal_classifier import MultimodalClassifier

log = logging.getLogger(__name__)

# Modality index labels — match CrossAttentionFusion token order
MODALITY_NAMES = ["image", "text", "metadata"]


# ── 1. GradCAM ────────────────────────────────────────────────────────────────

class _ImageOnlyWrapper(nn.Module):
    """
    Thin wrapper exposing only the image path of MultimodalClassifier to
    pytorch-grad-cam, which expects model(image_tensor) → logits.

    Text and metadata inputs are frozen as fixed tensors captured at
    construction time so GradCAM can backprop through the image path alone.
    """

    def __init__(
        self,
        model: MultimodalClassifier,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        metadata: torch.Tensor,
    ) -> None:
        super().__init__()
        self.model = model
        # Register as buffers so they follow device moves automatically
        self.register_buffer("input_ids",      input_ids)
        self.register_buffer("attention_mask", attention_mask)
        self.register_buffer("metadata",       metadata)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.model(
            image=image,
            input_ids=self.input_ids,
            attention_mask=self.attention_mask,
            metadata=self.metadata,
        )


def compute_gradcam(
    model: MultimodalClassifier,
    image: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    metadata: torch.Tensor,
    target_class: int | None = None,
    image_rgb_norm: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Compute GradCAM heatmap for the image modality.

    Args:
        model:          MultimodalClassifier in eval mode.
        image:          (1, 3, H, W) float32 — ImageNet-normalised.
        input_ids:      (1, L) int64
        attention_mask: (1, L) int64
        metadata:       (1, 3) float32
        target_class:   Class index to explain. If None, uses argmax of logits.
        image_rgb_norm: (H, W, 3) float32 in [0, 1] — the original image
                        normalised to [0,1] for overlay. If None, overlay
                        is skipped and only the raw heatmap is returned.

    Returns:
        dict with:
            heatmap      (H, W) float32 — raw GradCAM scores in [0, 1]
            overlay      (H, W, 3) float32 — heatmap blended onto image (if provided)
            target_class int — the class that was explained
    """
    model.eval()

    wrapper = _ImageOnlyWrapper(model, input_ids, attention_mask, metadata)

    # Target the last conv block of EfficientNet-B3.
    # blocks[-1] is the final MBConv block before global pooling.
    target_layer = [model.vision_encoder.backbone.blocks[-1]]

    with GradCAM(model=wrapper, target_layers=target_layer) as cam:
        targets = [ClassifierOutputTarget(target_class)] if target_class is not None else None
        grayscale_cam = cam(input_tensor=image, targets=targets)  # (1, H, W)

    heatmap = grayscale_cam[0]  # (H, W) float32

    result: dict[str, Any] = {
        "heatmap":      heatmap,
        "target_class": target_class if target_class is not None else int(np.argmax(
            wrapper(image).detach().cpu().numpy()
        )),
    }

    if image_rgb_norm is not None:
        result["overlay"] = show_cam_on_image(image_rgb_norm, heatmap, use_rgb=True)

    return result


# ── 2. Text attention ─────────────────────────────────────────────────────────

def compute_text_attention(
    model: MultimodalClassifier,
    image: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    metadata: torch.Tensor,
    tokenizer: Any,
) -> dict[str, Any]:
    """
    Extract per-token attention scores from BioClinicalBERT's last layer.

    Which words in the clinical note influenced the prediction most?

    Procedure:
        1. Forward pass with return_attentions=True
        2. Take last transformer layer attention: (B, num_heads, L, L)
        3. Average over heads: (L, L)
        4. Use the CLS token row (index 0) as "how much did CLS attend to each token"
        5. Mask padding tokens (attention_mask == 0)
        6. Normalise to sum = 1.0

    Args:
        model:     MultimodalClassifier in eval mode.
        tokenizer: The BioClinicalBERT tokenizer (for decoding token strings).
        Others:    Same shapes as compute_gradcam.

    Returns:
        dict with:
            tokens       list[str] — decoded token strings (no padding)
            scores       np.ndarray (N_tokens,) float32 — normalised attention
            input_ids    np.ndarray (L,) — raw token ids for downstream use
    """
    model.eval()
    with torch.no_grad():
        _, attentions = model(
            image=image,
            input_ids=input_ids,
            attention_mask=attention_mask,
            metadata=metadata,
            return_attentions=True,
        )

    # attentions["text"] is a tuple of per-layer tensors: (B, num_heads, L, L)
    # Take the last layer
    last_layer_attn = attentions["text"][-1]  # (B, num_heads, L, L)
    # Average over heads, take batch item 0
    avg_attn = last_layer_attn[0].mean(dim=0)  # (L, L)
    # CLS token row: how much did [CLS] attend to each position
    cls_attn = avg_attn[0]  # (L,)

    # Mask out padding positions
    mask = attention_mask[0].bool().cpu()  # (L,)
    cls_attn = cls_attn.cpu()
    cls_attn[~mask] = 0.0

    # Normalise
    total = cls_attn.sum()
    scores = (cls_attn / total if total > 0 else cls_attn).numpy()

    # Decode tokens (skip [PAD] positions)
    ids = input_ids[0].cpu().numpy()
    real_len = mask.sum().item()
    token_strings = tokenizer.convert_ids_to_tokens(ids[:real_len])

    return {
        "tokens":    token_strings,
        "scores":    scores[:real_len],
        "input_ids": ids,
    }


# ── 3. Modality attribution ───────────────────────────────────────────────────

def compute_modality_attribution(
    model: MultimodalClassifier,
    image: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    metadata: torch.Tensor,
) -> dict[str, Any]:
    """
    Estimate the relative contribution of each modality via cross-attention weights.

    The fusion transformer produces (B, num_heads, 3, 3) attention weights per layer,
    where position [i, j] = how much token i attends to token j.
    Token order: 0=image, 1=text, 2=metadata.

    We aggregate as follows:
        1. Stack layers: (num_layers, num_heads, 3, 3)
        2. Average over layers and heads: (3, 3)
        3. Sum over rows (how much each modality is attended TO): (3,)
        4. Normalise to [0, 1] summing to 1.0

    This gives a structural proxy for modality importance. It answers:
    "Which modality did the fusion module collectively attend to most?"

    Returns:
        dict with:
            scores      dict[str, float] — {"image": 0.X, "text": 0.X, "metadata": 0.X}
            matrix      np.ndarray (3, 3) — averaged attention matrix for heatmap plots
            modalities  list[str] — ["image", "text", "metadata"]
    """
    model.eval()
    with torch.no_grad():
        _, attentions = model(
            image=image,
            input_ids=input_ids,
            attention_mask=attention_mask,
            metadata=metadata,
            return_attentions=True,
        )

    # attentions["fusion"] is a list of (B, num_heads, 3, 3) tensors
    fusion_attns = attentions["fusion"]  # list[Tensor]

    # Stack: (num_layers, B, num_heads, 3, 3) → take B=0 → (num_layers, num_heads, 3, 3)
    stacked = torch.stack(fusion_attns, dim=0)[:, 0]  # (num_layers, num_heads, 3, 3)

    # Average over layers and heads
    avg_matrix = stacked.mean(dim=(0, 1)).cpu().numpy()  # (3, 3)

    # Column-sum: how much is each modality attended TO across all query positions
    col_sums = avg_matrix.sum(axis=0)  # (3,)
    total = col_sums.sum()
    normalised = col_sums / total if total > 0 else col_sums

    scores = {name: float(normalised[i]) for i, name in enumerate(MODALITY_NAMES)}

    return {
        "scores":     scores,
        "matrix":     avg_matrix,
        "modalities": MODALITY_NAMES,
    }


# ── Combined ──────────────────────────────────────────────────────────────────

def explain(
    model: MultimodalClassifier,
    image: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    metadata: torch.Tensor,
    tokenizer: Any,
    target_class: int | None = None,
    image_rgb_norm: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Run all three explainability signals in one call.

    Returns a combined dict with keys:
        gradcam     — output of compute_gradcam()
        text        — output of compute_text_attention()
        modality    — output of compute_modality_attribution()
    """
    return {
        "gradcam":  compute_gradcam(
            model, image, input_ids, attention_mask, metadata,
            target_class=target_class, image_rgb_norm=image_rgb_norm,
        ),
        "text":     compute_text_attention(
            model, image, input_ids, attention_mask, metadata, tokenizer,
        ),
        "modality": compute_modality_attribution(
            model, image, input_ids, attention_mask, metadata,
        ),
    }
