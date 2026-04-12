"""
src/api/main.py
----------------
FastAPI application for the DermaScan multimodal skin lesion classifier.

Endpoints:
    GET  /health   — liveness + model-loaded status
    POST /predict  — multipart image upload + form fields → PredictionResponse

The InferencePipeline is loaded once at startup via FastAPI lifespan and stored
in app.state. The checkpoint path is resolved in this order:
    1. CHECKPOINT_PATH environment variable
    2. Auto-discovery: newest *.ckpt in cfg.paths.checkpoint_dir

Usage (development):
    uvicorn src.api.main:app --reload --port 8000

Usage (Docker):
    CHECKPOINT_PATH=/app/checkpoints/best.ckpt uvicorn src.api.main:app --host 0.0.0.0
"""

from __future__ import annotations

import base64
import io
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from src.api.schemas import (
    ExplainabilityResult,
    GradCAMResult,
    HealthResponse,
    ModalityAttribution,
    PredictionResponse,
    TextAttentionResult,
)

log = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _numpy_to_b64_png(arr: np.ndarray) -> str:
    """
    Encode a (H, W) or (H, W, 3) numpy array as a base64 PNG string.

    Accepts both float32 [0, 1] (GradCAM heatmap) and uint8 [0, 255]
    (show_cam_on_image overlay). Converts float → uint8 only when needed.
    """
    if arr.dtype != np.uint8:
        arr = (arr * 255).clip(0, 255).astype(np.uint8)
    pil = Image.fromarray(arr)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _load_pipeline(cfg):
    """
    Load InferencePipeline from the best available checkpoint.

    Returns (pipeline, checkpoint_path) or (None, None) on failure.
    """
    from src.inference.pipeline import InferencePipeline

    # 1. Env var takes precedence
    ckpt_env = os.environ.get("CHECKPOINT_PATH")
    if ckpt_env:
        ckpt = Path(ckpt_env)
        if ckpt.is_file():
            log.info("Using checkpoint from CHECKPOINT_PATH env: %s", ckpt)
            return InferencePipeline.from_checkpoint(str(ckpt), cfg=cfg), str(ckpt)
        log.warning("CHECKPOINT_PATH set but file not found: %s", ckpt)

    # 2. Auto-discover newest checkpoint in cfg.paths.checkpoint_dir
    ckpt_dir = Path(cfg.paths.checkpoint_dir)
    if not ckpt_dir.is_absolute():
        # Anchor to project root (two levels up from src/api/)
        project_root = Path(__file__).parent.parent.parent
        ckpt_dir = project_root / ckpt_dir

    candidates = sorted(ckpt_dir.glob("*.ckpt")) if ckpt_dir.exists() else []
    if candidates:
        ckpt = candidates[-1]
        log.info("Auto-discovered checkpoint: %s", ckpt)
        return InferencePipeline.from_checkpoint(str(ckpt), cfg=cfg), str(ckpt)

    log.warning("No checkpoint found in %s — model will not be loaded.", ckpt_dir)
    return None, None


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the inference pipeline on startup; release on shutdown."""
    app.state.pipeline = None
    app.state.checkpoint_path = None

    try:
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra

        GlobalHydra.instance().clear()
        config_dir = (Path(__file__).parent.parent.parent / "configs").resolve()
        with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
            cfg = compose(config_name="config")

        # Resolve relative paths to absolute anchored at project root
        project_root = Path(__file__).parent.parent.parent
        from omegaconf import OmegaConf
        for key in ("paths.data_dir", "paths.output_dir", "paths.checkpoint_dir"):
            val = OmegaConf.select(cfg, key.replace(".", "/"))  # type: ignore[arg-type]
            if val and not Path(str(val)).is_absolute():
                OmegaConf.update(cfg, key, str(project_root / str(val)))

        pipeline, ckpt_path = _load_pipeline(cfg)
        app.state.pipeline = pipeline
        app.state.checkpoint_path = ckpt_path

    except Exception as exc:
        log.error("Pipeline load failed during startup: %s", exc, exc_info=True)

    yield

    app.state.pipeline = None
    log.info("Inference pipeline released.")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="DermaScan API",
    description=(
        "Multimodal skin lesion classification — research prototype. "
        "**Not approved for clinical use.**"
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # tighten in production
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health(request: Request) -> HealthResponse:
    """Liveness check. Returns whether the model is loaded."""
    return HealthResponse(
        status="ok",
        model_loaded=request.app.state.pipeline is not None,
        checkpoint_path=request.app.state.checkpoint_path,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
async def predict(
    request: Request,
    image: UploadFile = File(..., description="Dermoscopy image (JPEG or PNG)"),
    note: str = Form(default="", description="Clinical note text"),
    age: float | None = Form(default=None, description="Patient age in years"),
    sex: str | None = Form(default=None, description="'male' or 'female'"),
    localization: str | None = Form(default=None, description="Anatomical site of lesion"),
    run_explainability: bool = Form(default=True),
    target_class: int | None = Form(default=None),
) -> PredictionResponse:
    """
    Classify a skin lesion image with optional clinical note and metadata.

    Accepts multipart/form-data. Returns class probabilities and — when
    run_explainability=True — GradCAM overlay, text attention scores, and
    modality attribution weights.
    """
    pipeline = request.app.state.pipeline
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Check /health for status.",
        )

    image_bytes = await image.read()
    metadata = {
        "age":          age,
        "sex":          sex.strip().lower() if sex else None,
        "localization": localization.strip().lower() if localization else None,
    }

    result = pipeline.predict(
        image_bytes=image_bytes,
        note=note,
        metadata=metadata,
        target_class=target_class,
        run_explainability=run_explainability,
    )

    # Serialise numpy arrays → base64 PNG strings
    exp_out: ExplainabilityResult | None = None
    if result["explainability"] is not None:
        exp = result["explainability"]

        gradcam_out = GradCAMResult(
            heatmap_b64=_numpy_to_b64_png(exp["gradcam"]["heatmap"]),
            overlay_b64=(
                _numpy_to_b64_png(exp["gradcam"]["overlay"])
                if "overlay" in exp["gradcam"]
                else ""
            ),
            target_class=exp["gradcam"]["target_class"],
        )

        text_out = TextAttentionResult(
            tokens=exp["text"]["tokens"],
            scores=[float(s) for s in exp["text"]["scores"]],
        )

        mod_scores = exp["modality"]["scores"]
        modality_out = ModalityAttribution(
            image=mod_scores["image"],
            text=mod_scores["text"],
            metadata=mod_scores["metadata"],
        )

        exp_out = ExplainabilityResult(
            gradcam=gradcam_out,
            text=text_out,
            modality=modality_out,
        )

    return PredictionResponse(
        class_idx=result["class_idx"],
        class_name=result["class_name"],
        probabilities=result["probabilities"],
        logits=result["logits"],
        latency_ms=result["latency_ms"],
        explainability=exp_out,
    )
