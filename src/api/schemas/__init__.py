"""
src/api/schemas/__init__.py
----------------------------
Pydantic request / response models for the DermaScan API.

Shape contract (must stay in sync with frontend/src/types/prediction.ts):
  PredictionRequest  → POST /predict  body (JSON with base64 image)
  PredictionResponse ← POST /predict  response
  HealthResponse     ← GET  /health   response
"""

from __future__ import annotations

from pydantic import BaseModel, Field


# ── Sub-models ────────────────────────────────────────────────────────────────

class MetadataInput(BaseModel):
    """Optional patient metadata. All fields default to None (unknown)."""
    age: float | None = Field(default=None, ge=0, le=120, description="Patient age in years")
    sex: str | None = Field(default=None, description="'male' or 'female'")
    localization: str | None = Field(default=None, description="Anatomical site of lesion")


class GradCAMResult(BaseModel):
    """GradCAM heatmap for the image modality."""
    heatmap_b64: str = Field(description="Base64 PNG — grayscale heatmap (H×W)")
    overlay_b64: str = Field(default="", description="Base64 PNG — heatmap blended on image (H×W×3)")
    target_class: int = Field(description="Class index that was explained")


class TextAttentionResult(BaseModel):
    """Per-token attention scores from the last BioClinicalBERT layer."""
    tokens: list[str] = Field(description="Decoded token strings (no padding)")
    scores: list[float] = Field(description="Normalised attention weights, same length as tokens, sums to 1.0")


class ModalityAttribution(BaseModel):
    """Relative contribution of each input modality derived from cross-attention weights."""
    image: float = Field(ge=0.0, le=1.0)
    text: float = Field(ge=0.0, le=1.0)
    metadata: float = Field(ge=0.0, le=1.0)


class ExplainabilityResult(BaseModel):
    """Container for all three explainability signals."""
    gradcam: GradCAMResult
    text: TextAttentionResult
    modality: ModalityAttribution


# ── Request ───────────────────────────────────────────────────────────────────

class PredictionRequest(BaseModel):
    """
    JSON body for POST /predict.

    The multipart/form-data endpoint (UploadFile) is preferred for large images.
    This JSON variant is provided for programmatic API clients.
    """
    image_b64: str = Field(description="Base64-encoded JPEG or PNG bytes")
    note: str = Field(default="", description="Clinical note text (free text)")
    metadata: MetadataInput = Field(default_factory=MetadataInput)
    target_class: int | None = Field(
        default=None,
        description="Class index to explain with GradCAM. Defaults to predicted class.",
    )
    run_explainability: bool = Field(
        default=True,
        description="Set False to skip GradCAM/attention for faster batch scoring.",
    )


# ── Response ──────────────────────────────────────────────────────────────────

class PredictionResponse(BaseModel):
    """Full inference result returned by POST /predict."""
    class_idx: int = Field(description="Predicted class index (0–6)")
    class_name: str = Field(description="Predicted class name (e.g. 'melanoma')")
    probabilities: dict[str, float] = Field(
        description="Softmax probability per class name, values sum to 1.0",
    )
    logits: list[float] = Field(description="Raw pre-softmax logits (7 values)")
    latency_ms: float = Field(description="End-to-end wall-clock time in milliseconds")
    explainability: ExplainabilityResult | None = Field(
        default=None,
        description="Explainability signals. None if run_explainability=False.",
    )


# ── Health ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    """Response for GET /health."""
    status: str = Field(description="Always 'ok' while the process is running")
    model_loaded: bool = Field(description="True if InferencePipeline loaded successfully")
    checkpoint_path: str | None = Field(
        default=None,
        description="Absolute path to the loaded checkpoint, or None if not loaded",
    )
