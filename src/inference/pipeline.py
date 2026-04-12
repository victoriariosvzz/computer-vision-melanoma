"""
src/inference/pipeline.py
--------------------------
End-to-end inference pipeline for the multimodal skin lesion classifier.

Accepts raw inputs (image bytes, clinical note string, patient metadata dict),
runs preprocessing, model inference, and optionally all three explainability
signals, then returns a structured result dict.

Designed for two use-cases:
  - API endpoint (src/api/main.py) — call predict() per request
  - Gradio app (frontend/gradio_app.py) — same interface, render overlays

Usage:
    pipeline = InferencePipeline.from_checkpoint(
        checkpoint_path="outputs/checkpoints/best.ckpt",
        cfg=cfg,
    )
    result = pipeline.predict(
        image_bytes=open("lesion.jpg", "rb").read(),
        note="55-year-old male with a changing pigmented lesion on the back.",
        metadata={"age": 55, "sex": "male", "localization": "back"},
    )
"""

from __future__ import annotations

import io
import logging
import time
from pathlib import Path
from typing import Any

import albumentations as A
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from omegaconf import DictConfig
from PIL import Image
from transformers import AutoTokenizer

from src.data.dataset import LOC_MAP, SEX_MAP
from src.inference.explainability import (
    compute_gradcam,
    compute_modality_attribution,
    compute_text_attention,
)
from src.models.multimodal_classifier import MultimodalClassifier
from src.training.lightning_module import MultimodalLightningModule

log = logging.getLogger(__name__)

# ImageNet statistics — must match the training transforms
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD  = (0.229, 0.224, 0.225)


def _build_transforms(image_size: int = 224) -> A.Compose:
    """Inference-time transforms: resize + ImageNet normalise + to tensor."""
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ToTensorV2(),
    ])


def _encode_metadata(
    age: float | None,
    sex: str | None,
    localization: str | None,
) -> torch.Tensor:
    """
    Encode patient metadata into the same (3,) float32 format as SkinLesionDataset.

        age_norm = age / 90.0   (None → -1.0)
        sex_idx  = 0 male | 1 female | 2 unknown
        loc_idx  = 0–12 named sites | 13 unknown  (see LOC_MAP)
    """
    age_norm = float(age) / 90.0 if age is not None else -1.0

    sex_str  = (sex or "").lower().strip()
    sex_idx  = float(SEX_MAP.get(sex_str, 2))

    loc_str  = (localization or "").lower().strip()
    loc_idx  = float(LOC_MAP.get(loc_str, 13))

    return torch.tensor([age_norm, sex_idx, loc_idx], dtype=torch.float32)


class InferencePipeline:
    """
    End-to-end multimodal inference pipeline.

    Args:
        model:     MultimodalClassifier in eval mode.
        cfg:       Hydra DictConfig — needs cfg.data.class_names,
                   cfg.data.text.tokenizer_name, cfg.data.max_token_len.
        device:    torch.device. Defaults to CUDA if available, else CPU.
    """

    def __init__(
        self,
        model: MultimodalClassifier,
        cfg: DictConfig,
        device: torch.device | None = None,
    ) -> None:
        self.cfg    = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = model.eval().to(self.device)

        self.class_names: list[str] = list(cfg.data.class_names)

        tokenizer_name: str = cfg.data.text.tokenizer_name
        log.info("Loading tokenizer: %s", tokenizer_name)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_token_len: int = cfg.data.max_token_len

        self.transforms = _build_transforms(image_size=224)

    # ── Construction ──────────────────────────────────────────────────────────

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        cfg: DictConfig,
        device: torch.device | None = None,
        class_weights: torch.Tensor | None = None,
    ) -> "InferencePipeline":
        """
        Load a trained pipeline from a Lightning checkpoint.

        The checkpoint was saved by MultimodalLightningModule. We reconstruct
        the LightningModule (passing cfg + class_weights so the model can be
        built), then extract the inner MultimodalClassifier for inference.

        Args:
            checkpoint_path: Path to *.ckpt produced by ModelCheckpoint.
            cfg:             Hydra DictConfig (same structure used during training).
            device:          Target device. Defaults to CUDA → CPU.
            class_weights:   Optional; only needed if you want loss weights in
                             the lightning module, not used for inference.
        """
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        log.info("Loading checkpoint: %s", checkpoint_path)
        lightning_module = MultimodalLightningModule.load_from_checkpoint(
            str(checkpoint_path),
            cfg=cfg,
            class_weights=class_weights,
            map_location="cpu",
        )
        return cls(model=lightning_module.model, cfg=cfg, device=device)

    # ── Preprocessing ─────────────────────────────────────────────────────────

    def _preprocess_image(
        self, image_bytes: bytes
    ) -> tuple[torch.Tensor, np.ndarray]:
        """
        Decode bytes → (1, 3, H, W) float32 tensor on device.

        Also returns the [0, 1]-normalised RGB array (H, W, 3) float32 needed
        for GradCAM overlay blending.
        """
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_np  = np.array(pil_img, dtype=np.float32)

        # Resize to 224×224 before grabbing the [0,1] copy for overlay
        resized    = A.Resize(224, 224)(image=img_np)["image"]
        rgb_norm   = resized / 255.0  # (H, W, 3) in [0, 1] — for GradCAM overlay

        transformed = self.transforms(image=np.array(pil_img))["image"]  # (3, H, W)
        tensor = transformed.unsqueeze(0).to(self.device)                # (1, 3, H, W)
        return tensor, rgb_norm

    def _preprocess_note(
        self, note: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokenize note → (1, L) int64 tensors on device."""
        encoded = self.tokenizer(
            note,
            max_length=self.max_token_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids      = encoded["input_ids"].to(self.device)       # (1, L)
        attention_mask = encoded["attention_mask"].to(self.device)  # (1, L)
        return input_ids, attention_mask

    def _preprocess_metadata(
        self, metadata: dict[str, Any]
    ) -> torch.Tensor:
        """Encode metadata dict → (1, 3) float32 tensor on device."""
        vec = _encode_metadata(
            age          = metadata.get("age"),
            sex          = metadata.get("sex"),
            localization = metadata.get("localization"),
        )
        return vec.unsqueeze(0).to(self.device)  # (1, 3)

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict(
        self,
        image_bytes: bytes,
        note: str = "",
        metadata: dict[str, Any] | None = None,
        target_class: int | None = None,
        run_explainability: bool = True,
    ) -> dict[str, Any]:
        """
        Run end-to-end inference on a single sample.

        Args:
            image_bytes:       Raw JPEG/PNG bytes.
            note:              Clinical note string. Empty string is valid.
            metadata:          Dict with optional keys: age (float), sex (str),
                               localization (str). Missing keys default to unknown.
            target_class:      Class index to explain with GradCAM. If None, uses
                               the predicted class (argmax).
            run_explainability: If False, skips GradCAM / text attention /
                               modality attribution. Useful for high-throughput
                               batch scoring.

        Returns:
            {
                "class_idx":    int — predicted class index (0–6)
                "class_name":   str — predicted class name
                "probabilities":dict[str, float] — softmax per class
                "logits":       list[float] — raw logits
                "latency_ms":   float — wall-clock inference time in ms
                "explainability": {
                    "gradcam":  {heatmap, overlay (H,W,3 uint8), target_class}
                    "text":     {tokens, scores, input_ids}
                    "modality": {scores, matrix, modalities}
                } | None  (if run_explainability=False)
            }
        """
        if metadata is None:
            metadata = {}

        t0 = time.perf_counter()

        # ── Preprocessing ─────────────────────────────────────────────────────
        image_tensor, rgb_norm = self._preprocess_image(image_bytes)
        input_ids, attention_mask = self._preprocess_note(note)
        metadata_tensor = self._preprocess_metadata(metadata)

        # ── Forward pass ──────────────────────────────────────────────────────
        self.model.eval()
        with torch.no_grad():
            logits = self.model(
                image          = image_tensor,
                input_ids      = input_ids,
                attention_mask = attention_mask,
                metadata       = metadata_tensor,
            )  # (1, num_classes)

        probs    = logits.softmax(dim=-1)[0].cpu().numpy()   # (num_classes,)
        logits_np = logits[0].cpu().numpy()
        class_idx = int(np.argmax(probs))

        latency_ms = (time.perf_counter() - t0) * 1_000

        result: dict[str, Any] = {
            "class_idx":     class_idx,
            "class_name":    self.class_names[class_idx],
            "probabilities": {
                name: float(probs[i])
                for i, name in enumerate(self.class_names)
            },
            "logits":        logits_np.tolist(),
            "latency_ms":    round(latency_ms, 2),
            "explainability": None,
        }

        # ── Explainability ────────────────────────────────────────────────────
        if run_explainability:
            explain_target = target_class if target_class is not None else class_idx

            gradcam_result = compute_gradcam(
                model          = self.model,
                image          = image_tensor,
                input_ids      = input_ids,
                attention_mask = attention_mask,
                metadata       = metadata_tensor,
                target_class   = explain_target,
                image_rgb_norm = rgb_norm,
            )

            text_result = compute_text_attention(
                model          = self.model,
                image          = image_tensor,
                input_ids      = input_ids,
                attention_mask = attention_mask,
                metadata       = metadata_tensor,
                tokenizer      = self.tokenizer,
            )

            modality_result = compute_modality_attribution(
                model          = self.model,
                image          = image_tensor,
                input_ids      = input_ids,
                attention_mask = attention_mask,
                metadata       = metadata_tensor,
            )

            result["explainability"] = {
                "gradcam":  gradcam_result,
                "text":     text_result,
                "modality": modality_result,
            }

        return result
