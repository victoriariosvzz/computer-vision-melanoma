"""
app/gradio_app.py
------------------
Gradio demo for the DermaScan multimodal skin lesion classifier.

Usage:
    # Normal mode — requires a trained checkpoint
    python app/gradio_app.py --checkpoint outputs/checkpoints/best.ckpt

    # Demo mode — random predictions, no checkpoint required
    python app/gradio_app.py --demo_mode

    # HuggingFace Spaces (demo mode is the default without a checkpoint)
    CHECKPOINT_PATH=outputs/checkpoints/best.ckpt python app/gradio_app.py

    # Public share link
    python app/gradio_app.py --demo_mode --share

MEDICAL DISCLAIMER:
    This tool is a research prototype. It is NOT approved for clinical use.
    Predictions must not inform diagnostic or treatment decisions.
    Always consult a qualified dermatologist.
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import sys
from pathlib import Path

import gradio as gr
import matplotlib
matplotlib.use("Agg")  # headless backend — must be set before pyplot import
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# ── Path setup ────────────────────────────────────────────────────────────────
# Ensure project root is importable when the script is run from any working dir.
_ROOT = Path(__file__).parent.parent.resolve()
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

log = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

CLASS_NAMES: list[str] = [
    "actinic_keratosis",
    "basal_cell_carcinoma",
    "dermatofibroma",
    "melanoma",
    "melanocytic_nv",
    "squamous_cell_carcinoma",
    "vascular_lesion",
]

CLASS_LABELS: list[str] = [
    "Actinic Keratosis",
    "Basal Cell Carcinoma",
    "Dermatofibroma",
    "Melanoma",
    "Melanocytic Nevus",
    "Squamous Cell Carcinoma",
    "Vascular Lesion",
]

LOCALIZATION_OPTIONS: list[str] = [
    "", "back", "chest", "face", "scalp", "ear", "neck",
    "trunk", "upper extremity", "lower extremity",
    "hand", "foot", "acral", "genital",
]

DISCLAIMER_MD = (
    "> ⚠️ **Research tool only — NOT for clinical use.**  \n"
    "> Predictions must not inform diagnostic or treatment decisions.  \n"
    "> Always consult a qualified dermatologist."
)


# ── Demo-mode helpers ─────────────────────────────────────────────────────────

def _coarse_random_heatmap(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """
    Generate a smooth-looking random heatmap via coarse sampling + bilinear upscale.
    No scipy dependency — uses PIL resize.
    """
    coarse = rng.random((28, 28)).astype(np.float32)
    pil    = Image.fromarray((coarse * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    arr    = np.array(pil).astype(np.float32) / 255.0
    arr    = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    return arr


def _apply_jet_overlay(heatmap: np.ndarray, image_np: np.ndarray) -> np.ndarray:
    """Blend a [0,1] heatmap over an RGB uint8 image using the jet colormap."""
    cmap        = plt.get_cmap("jet")
    colored     = cmap(heatmap)[:, :, :3]                   # (H, W, 3) float64
    image_float = image_np.astype(np.float32) / 255.0
    overlay     = 0.5 * image_float + 0.5 * colored
    return (overlay * 255).clip(0, 255).astype(np.uint8)


def _demo_predict(
    image_np: np.ndarray | None,
    note: str,
    age: float | None,
    sex: str | None,
    localization: str | None,
) -> tuple[dict, np.ndarray, list[tuple[str, float]], dict[str, float]]:
    """Return plausible-looking random outputs — no model required."""
    rng   = np.random.default_rng()
    raw   = rng.exponential(scale=1.0, size=len(CLASS_NAMES))
    probs = raw / raw.sum()

    probabilities = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}

    if image_np is not None:
        h, w   = image_np.shape[:2]
        heatmap = _coarse_random_heatmap(h, w, rng)
        overlay = _apply_jet_overlay(heatmap, image_np)
    else:
        overlay = np.zeros((224, 224, 3), dtype=np.uint8)

    # Fake tokenised attention from the note or default tokens
    tokens = (note.split()[:10] if note.strip() else
              ["[CLS]", "pigmented", "lesion", "irregular", "border",
               "changing", "back", "male", "55", "[SEP]"])
    raw_scores = rng.random(len(tokens))
    norm_scores = raw_scores / raw_scores.sum()
    top5 = sorted(zip(tokens, norm_scores.tolist()), key=lambda x: -x[1])[:5]

    mod_raw    = rng.random(3)
    modality   = {
        "image":    float(mod_raw[0] / mod_raw.sum()),
        "text":     float(mod_raw[1] / mod_raw.sum()),
        "metadata": float(mod_raw[2] / mod_raw.sum()),
    }

    return probabilities, overlay, top5, modality


# ── Plot factories ────────────────────────────────────────────────────────────

def _prob_figure(probabilities: dict[str, float]) -> plt.Figure:
    """Horizontal bar chart of all class probabilities. Top class in red."""
    labels = [CLASS_LABELS[CLASS_NAMES.index(k)] for k in CLASS_NAMES]
    probs  = [probabilities.get(k, 0.0) for k in CLASS_NAMES]
    top    = int(np.argmax(probs))
    colors = ["#4C72B0"] * len(labels)
    colors[top] = "#D62728"

    fig, ax = plt.subplots(figsize=(6, 3.2))
    bars = ax.barh(labels, probs, color=colors, height=0.6)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Probability", fontsize=9)
    ax.set_title("Class Probabilities", fontsize=10, fontweight="bold")
    ax.tick_params(axis="y", labelsize=8)
    for bar, prob in zip(bars, probs):
        ax.text(
            bar.get_width() + 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{prob:.1%}",
            va="center", fontsize=7.5,
        )
    fig.tight_layout()
    return fig


def _modality_figure(modality: dict[str, float]) -> plt.Figure:
    """Bar chart of image / text / metadata attribution weights."""
    labels = ["Image", "Text", "Metadata"]
    values = [modality.get("image", 0.0), modality.get("text", 0.0), modality.get("metadata", 0.0)]
    colors = ["#4C72B0", "#55A868", "#C44E52"]

    fig, ax = plt.subplots(figsize=(4, 2.2))
    bars = ax.barh(labels, values, color=colors, height=0.5)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Attribution weight", fontsize=9)
    ax.set_title("Modality Contribution", fontsize=10, fontweight="bold")
    ax.tick_params(axis="y", labelsize=9)
    for bar, v in zip(bars, values):
        ax.text(v + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{v:.1%}", va="center", fontsize=8)
    fig.tight_layout()
    return fig


def _attention_markdown(top5: list[tuple[str, float]]) -> str:
    """Format top-5 tokens as a markdown table."""
    rows = ["| Token | Score |", "|-------|-------|"]
    for token, score in top5:
        rows.append(f"| `{token}` | {score:.3f} |")
    return "\n".join(rows)


# ── Pipeline loading ──────────────────────────────────────────────────────────

def _load_pipeline(checkpoint_path: str):
    """
    Load InferencePipeline from a Lightning checkpoint.
    Returns (pipeline, cfg) or (None, None) on failure.
    """
    try:
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra
        from omegaconf import OmegaConf

        GlobalHydra.instance().clear()
        config_dir = (_ROOT / "configs").resolve()
        with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
            cfg = compose(config_name="config")

        # Resolve relative paths to absolute
        for key in ("paths.data_dir", "paths.output_dir", "paths.checkpoint_dir"):
            val = OmegaConf.select(cfg, key.replace(".", "/"))  # type: ignore[arg-type]
            if val and not Path(str(val)).is_absolute():
                OmegaConf.update(cfg, key, str(_ROOT / str(val)))

        from src.inference.pipeline import InferencePipeline
        pipeline = InferencePipeline.from_checkpoint(checkpoint_path, cfg=cfg)
        log.info("Pipeline loaded: %s", checkpoint_path)
        return pipeline, cfg

    except Exception as exc:
        log.error("Failed to load pipeline: %s", exc, exc_info=True)
        return None, None


# ── Core predict function ─────────────────────────────────────────────────────

def make_predict_fn(pipeline, demo_mode: bool):
    """
    Return a Gradio-compatible predict function.

    Outputs (in order):
        0. predicted_label  str  (markdown)
        1. overlay          np.ndarray | None  (GradCAM overlay, H×W×3 uint8)
        2. prob_fig         plt.Figure
        3. attn_md          str  (markdown table)
        4. mod_fig          plt.Figure
    """

    def predict_fn(
        image,          # numpy (H, W, 3) uint8 from gr.Image
        note: str,
        age: float | None,
        sex: str | None,
        localization: str | None,
    ):
        if image is None:
            return "Upload an image to run analysis.", None, None, "", None

        image_np = np.array(image, dtype=np.uint8)

        if demo_mode or pipeline is None:
            probs, overlay, top5, modality = _demo_predict(
                image_np, note, age, sex, localization
            )
        else:
            # Convert numpy → JPEG bytes for the pipeline
            buf = io.BytesIO()
            Image.fromarray(image_np).save(buf, format="JPEG", quality=95)
            image_bytes = buf.getvalue()

            metadata: dict = {}
            if age is not None:
                try:
                    metadata["age"] = float(age)
                except (TypeError, ValueError):
                    pass
            if sex:
                metadata["sex"] = str(sex).strip().lower()
            if localization:
                metadata["localization"] = str(localization).strip().lower()

            result  = pipeline.predict(
                image_bytes=image_bytes,
                note=note or "",
                metadata=metadata,
                run_explainability=True,
            )
            probs   = result["probabilities"]
            exp     = result.get("explainability")

            if exp and "overlay" in exp["gradcam"]:
                raw = exp["gradcam"]["overlay"]
                # show_cam_on_image returns uint8; pipeline may return float32
                overlay = raw if raw.dtype == np.uint8 else (raw * 255).clip(0, 255).astype(np.uint8)
            else:
                overlay = image_np

            top5    = (
                sorted(
                    zip(exp["text"]["tokens"], exp["text"]["scores"]),
                    key=lambda x: -x[1],
                )[:5]
                if exp else []
            )
            modality = exp["modality"]["scores"] if exp else {"image": 0.33, "text": 0.33, "metadata": 0.34}

        top_class  = max(probs, key=probs.get)   # type: ignore[arg-type]
        top_prob   = probs[top_class]
        label_text = f"**{top_class.replace('_', ' ').title()}** — {top_prob:.1%} confidence"

        return (
            label_text,
            overlay,
            _prob_figure(probs),
            _attention_markdown(top5),
            _modality_figure(modality),
        )

    return predict_fn


# ── Gradio UI ─────────────────────────────────────────────────────────────────

def build_ui(predict_fn, demo_mode: bool) -> gr.Blocks:
    title    = "DermaScan — Multimodal Skin Lesion Classifier"
    subtitle = " *(Demo Mode — random predictions)*" if demo_mode else ""

    with gr.Blocks(title="DermaScan", theme=gr.themes.Soft()) as demo:
        gr.Markdown(f"# {title}{subtitle}")
        gr.Markdown(DISCLAIMER_MD)
        gr.Markdown(
            "Upload a dermoscopy image and provide optional patient context "
            "to classify the lesion and visualise model attention."
        )

        with gr.Row():
            # ── Inputs ────────────────────────────────────────────────────────
            with gr.Column(scale=1, min_width=340):
                image_input = gr.Image(
                    label="Dermoscopy Image",
                    type="numpy",
                    height=280,
                )
                note_input = gr.Textbox(
                    label="Clinical Note",
                    placeholder=(
                        "e.g. 55-year-old male with a 6mm irregularly pigmented "
                        "lesion on the back with recent growth."
                    ),
                    lines=4,
                )
                with gr.Row():
                    age_input = gr.Number(
                        label="Age",
                        precision=0,
                        minimum=0,
                        maximum=120,
                    )
                    sex_input = gr.Dropdown(
                        label="Sex",
                        choices=["", "male", "female"],
                        value="",
                    )
                with gr.Row():
                    loc_input = gr.Dropdown(
                        label="Localization",
                        choices=LOCALIZATION_OPTIONS,
                        value="",
                    )
                submit_btn = gr.Button("Analyse", variant="primary", size="lg")

            # ── Primary outputs ────────────────────────────────────────────────
            with gr.Column(scale=1, min_width=340):
                pred_label  = gr.Markdown(label="Prediction")
                overlay_out = gr.Image(label="GradCAM Overlay", height=280)
                prob_plot   = gr.Plot(label="Class Probabilities")

        # ── Secondary outputs ──────────────────────────────────────────────────
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Top-5 Clinical Note Attention")
                attn_out = gr.Markdown()
            with gr.Column():
                mod_plot = gr.Plot(label="Modality Contribution")

        # ── Examples ──────────────────────────────────────────────────────────
        gr.Examples(
            examples=[
                [
                    None,
                    "55-year-old male with a 6mm changing pigmented lesion on the back.",
                    55, "male", "back",
                ],
                [
                    None,
                    "32-year-old female with a small pink pearly papule on the nose.",
                    32, "female", "face",
                ],
                [
                    None,
                    "Patient presents with an asymptomatic flesh-coloured firm nodule on the lower leg.",
                    67, "female", "lower extremity",
                ],
            ],
            inputs=[image_input, note_input, age_input, sex_input, loc_input],
            label="Example Inputs",
        )

        submit_btn.click(
            fn=predict_fn,
            inputs=[image_input, note_input, age_input, sex_input, loc_input],
            outputs=[pred_label, overlay_out, prob_plot, attn_out, mod_plot],
        )

    return demo


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="DermaScan Gradio demo")
    parser.add_argument(
        "--demo_mode", action="store_true",
        help="Use random predictions — no checkpoint required (e.g. HuggingFace Spaces)",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to Lightning .ckpt file (overrides CHECKPOINT_PATH env var)",
    )
    parser.add_argument("--share", action="store_true", help="Create a public share link")
    parser.add_argument("--port", type=int, default=7860)
    # parse_known_args avoids conflicts with Gradio's own CLI flags
    args, _ = parser.parse_known_args()

    # ── Resolve checkpoint ────────────────────────────────────────────────────
    checkpoint_path: str | None = (
        args.checkpoint
        or os.environ.get("CHECKPOINT_PATH")
    )

    if checkpoint_path is None and not args.demo_mode:
        default_dir = _ROOT / "outputs" / "checkpoints"
        candidates  = sorted(default_dir.glob("*.ckpt")) if default_dir.exists() else []
        if candidates:
            checkpoint_path = str(candidates[-1])
            log.info("Auto-discovered checkpoint: %s", checkpoint_path)
        else:
            log.warning("No checkpoint found — falling back to demo mode.")
            args.demo_mode = True

    # ── Load pipeline ─────────────────────────────────────────────────────────
    pipeline = None
    if not args.demo_mode and checkpoint_path:
        pipeline, _ = _load_pipeline(checkpoint_path)
        if pipeline is None:
            log.warning("Pipeline load failed — falling back to demo mode.")
            args.demo_mode = True

    # ── Build and launch UI ───────────────────────────────────────────────────
    predict_fn = make_predict_fn(pipeline=pipeline, demo_mode=args.demo_mode)
    demo       = build_ui(predict_fn=predict_fn, demo_mode=args.demo_mode)
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s — %(message)s")
    main()
