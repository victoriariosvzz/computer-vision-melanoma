# DermaScan — Multimodal Skin Lesion Classifier

> ⚠️ **Research prototype — NOT for clinical use. Not a medical device. Not CE-marked.
> Predictions must not inform diagnostic or treatment decisions.
> Always consult a qualified dermatologist.**

[![CI](https://github.com/YOUR_USERNAME/dermascan/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/dermascan/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2-EE4C2C.svg)](https://pytorch.org/)
[![Lightning](https://img.shields.io/badge/Lightning-2.2-792EE5.svg)](https://lightning.ai/)
[![HuggingFace](https://img.shields.io/badge/🤗%20HuggingFace-BioClinicalBERT-FFD21E.svg)](https://huggingface.co/emilyalsentzer/Bio_ClinicalBERT)
[![MLflow](https://img.shields.io/badge/MLflow-2.10-0194E2.svg)](https://mlflow.org/)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED.svg)](Dockerfile)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## What it is — and why it's different

DermaScan classifies dermoscopy images into 7 skin lesion categories using **three input modalities fused with cross-attention**: the dermoscopy image (EfficientNet-B3), a free-text clinical note (BioClinicalBERT), and structured patient metadata (age, sex, anatomical site). Most published dermatology AI systems use images alone. DermaScan treats the clinical note and patient context as first-class inputs, because that is how dermatologists actually reason — a 6mm irregularly-pigmented lesion on the back of a 55-year-old male who reports recent growth is a different clinical problem than the same image with no context.

Every prediction ships with three explainability signals: **GradCAM** highlighting which image regions drove the decision, **text attention** showing which words in the clinical note were most attended to, and **modality attribution** reporting the relative contribution of image, text, and metadata to the final prediction.

🔗 **[Live Demo — HuggingFace Spaces](https://huggingface.co/spaces/YOUR_USERNAME/dermascan)**
📋 **[Model Card](MODEL_CARD.md)**

---

## Architecture

```
 Input
 ┌──────────────────┐  ┌──────────────────────┐  ┌─────────────────────┐
 │  Dermoscopy      │  │  Clinical Note       │  │  Patient Metadata   │
 │  Image (JPEG)    │  │  (free text)         │  │  age · sex · site   │
 └────────┬─────────┘  └──────────┬───────────┘  └──────────┬──────────┘
          │                       │                          │
          ▼                       ▼                          ▼
 ┌──────────────────┐  ┌──────────────────────┐  ┌─────────────────────┐
 │  VisionEncoder   │  │  TextEncoder         │  │  MetadataEncoder    │
 │  EfficientNet-B3 │  │  BioClinicalBERT     │  │  3-layer MLP        │
 │  (timm, frozen   │  │  CLS pooling         │  │  3 → 64 → 128 → 512 │
 │  in phase 1)     │  │  (frozen phase 1)    │  │                     │
 │  1536 → 512      │  │  768 → 512           │  │  → 512              │
 └────────┬─────────┘  └──────────┬───────────┘  └──────────┬──────────┘
          │  (B, 512)             │  (B, 512)               │  (B, 512)
          └───────────────────────┴─────────────────────────┘
                                  │
                                  ▼
                    ┌─────────────────────────┐
                    │  CrossAttentionFusion   │
                    │  Learnable modality     │
                    │  type embeddings        │
                    │  2-layer pre-norm       │
                    │  TransformerEncoder     │
                    │  (3 tokens × 512 dim)   │
                    │  → flatten → 512        │
                    └────────────┬────────────┘
                                 │  (B, 512)
                                 ▼
                    ┌────────────────────────┐
                    │  Classification Head   │
                    │  512 → 256 → 7         │
                    │  LayerNorm · GELU      │
                    │  Dropout(0.2)          │
                    └────────────┬───────────┘
                                 │
                                 ▼
                    ┌────────────────────────┐
                    │  Output                │
                    │  7-class logits        │
                    │  + GradCAM heatmap     │
                    │  + text attention      │
                    │  + modality scores     │
                    └────────────────────────┘
```

**Training pipeline:**

```
HAM10000 + ISIC 2020
        │
        ▼
src/data/prepare.py         — merge CSVs, stratified split, class_weights.json
src/data/generate_notes.py  — Claude Haiku synthetic clinical notes (resume-safe)
        │
        ▼
SkinLesionDataset       — image + tokenized note + metadata tensor + label
WeightedRandomSampler   — class-balanced batches (melanocytic_nv = 67% of data)
        │
        ▼
Phase 1: freeze EfficientNet + BERT → train projections + fusion + head (N epochs)
Phase 2: unfreeze all → full fine-tune at backbone LR / 10
        │
        ▼
MLflow experiment tracking → ModelCheckpoint (val/auroc) → EarlyStopping
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Vision encoder | EfficientNet-B3 via `timm` (pretrained ImageNet) |
| Text encoder | `emilyalsentzer/Bio_ClinicalBERT` via HuggingFace Transformers |
| Metadata encoder | 3-layer MLP (LayerNorm + GELU throughout) |
| Fusion | 2-layer pre-norm TransformerEncoder (cross-attention, 8 heads) |
| Training framework | PyTorch Lightning 2.2 |
| Loss | CrossEntropyLoss with class weights + label smoothing 0.1 |
| Augmentation | Albumentations + custom `HairAugmentation` (dermoscopy-specific) |
| Config management | Hydra 1.3 |
| Experiment tracking | MLflow (file-store, checkpoint artifact logging) |
| Explainability | pytorch-grad-cam (GradCAM), BERT attention, cross-attn weights |
| Synthetic notes | Anthropic Claude Haiku API |
| API | FastAPI + Pydantic v2 + python-multipart |
| Demo | Gradio 4 (`--demo_mode` for HuggingFace Spaces without checkpoint) |
| CI | GitHub Actions (ruff + pytest, Python 3.11) |
| Containerisation | Docker multi-stage + Docker Compose |

---

## Quickstart

### Prerequisites

- Python 3.11
- Kaggle API credentials (`~/.kaggle/kaggle.json`) for dataset download
- Anthropic API key for note generation (or use `--dry_run` to test without)

### Setup

```bash
# 1. Clone and install
git clone https://github.com/YOUR_USERNAME/dermascan.git
cd dermascan
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 2. Download datasets (HAM10000 + ISIC 2020 via Kaggle)
bash scripts/run_pipeline.sh        # or see scripts/ for individual steps

# 3. Prepare data (merge CSVs, compute class weights, stratified split)
python src/data/prepare.py

# 4. Generate synthetic clinical notes (Claude Haiku)
export ANTHROPIC_API_KEY=sk-ant-...
python src/data/generate_notes.py --split train
python src/data/generate_notes.py --split val
python src/data/generate_notes.py --split test
# Dry-run (no API calls, prints 5 notes):
python src/data/generate_notes.py --dry_run

# 5. Smoke test on dev subset (fast — ~2 epochs, CPU-friendly)
python src/training/train_multimodal.py \
    train.trainer.max_epochs=2 \
    data.batch_size=4 \
    data.num_workers=0

# 6. Full training (run on GPU machine)
python src/training/train_multimodal.py

# 7. Launch Gradio demo (no checkpoint needed in demo mode)
python app/gradio_app.py --demo_mode
# With checkpoint:
python app/gradio_app.py --checkpoint outputs/checkpoints/best.ckpt
```

### API

```bash
uvicorn src.api.main:app --reload --port 8000
# Docs: http://localhost:8000/docs
```

```bash
curl -X POST http://localhost:8000/predict \
  -F "image=@lesion.jpg" \
  -F "note=55-year-old male with a changing 6mm lesion on the back." \
  -F "age=55" -F "sex=male" -F "localization=back" | jq .
```

---

## Results

Results below are placeholders. This table will be updated after full training on the complete HAM10000 + ISIC 2020 dataset on a GPU machine.

| Class | Accuracy | Macro F1 | AUROC |
|-------|----------|----------|-------|
| actinic_keratosis | — | — | — |
| basal_cell_carcinoma | — | — | — |
| dermatofibroma | — | — | — |
| melanoma | — | — | — |
| melanocytic_nv | — | — | — |
| squamous_cell_carcinoma | — | — | — |
| vascular_lesion | — | — | — |
| **Macro average** | **—** | **—** | **—** |

> Metrics reported on held-out test set (15% stratified split, never seen during training). Baseline: single-modality EfficientNet-B3 (image only) trained on the same split — multimodal delta reported once training completes.

---

## Key Design Decisions

**Why cross-attention instead of simple concatenation?**
Concatenation treats the three modalities as independent feature vectors and lets the classification head sort out the relationships. Cross-attention lets the modalities attend to each other before classification — the image can up-weight or down-weight its own features based on what the clinical note says, and vice versa. This mirrors clinical reasoning: a dermatologist interprets an image differently depending on the patient's age, skin type, and reported lesion history. Cross-attention also produces interpretable attention weights per modality pair, which the modality attribution signal exposes directly.

**Why BioClinicalBERT over general-domain BERT?**
BioClinicalBERT was pretrained on MIMIC-III clinical notes — the same register and vocabulary as our synthetic notes (abbreviations, drug names, anatomical terms, symptom descriptions). General-domain BERT has never seen "acral lentiginous", "dermoscopic ABCD criteria", or "Fitzpatrick type IV" in training. Domain pretraining has been consistently shown to outperform general pretraining on clinical NLP tasks even without fine-tuning, so the 440 MB download cost is justified.

**Why synthetic clinical notes?**
HAM10000 and ISIC 2020 ship only structured metadata (age, sex, localization), not free-text clinical notes. Generating notes with Claude Haiku gives the text encoder a real signal to learn from while preserving the structured metadata for the metadata encoder. The generation prompt instructs the model to describe findings without stating the diagnosis — the note encodes clinical context, not the answer. Notes are generated once and cached; generation is resume-safe so interrupted runs pick up where they left off.

**Why EfficientNet-B3?**
EfficientNet-B3 (1536 feature dim, 12M params) hits the best accuracy/compute trade-off among the EfficientNet family for the dermoscopy image size (224×224). B4 and B5 offer marginal gains on dermatology benchmarks at significantly higher memory cost, which matters when running three encoders simultaneously. The timm implementation includes pretrained ImageNet weights and the `num_classes=0` flag removes the classification head cleanly, returning pooled features directly.

**Why label smoothing?**
The HAM10000 labels are single-annotator ground truth from clinical metadata and histology — they are noisy at the margins. A model trained with hard labels (0/1) learns to produce overconfident softmax distributions, which degrades calibration (ECE) and generalisation to out-of-distribution lesions. Label smoothing 0.1 regularises the output distribution toward a uniform floor, preventing overconfident predictions and improving ECE. It's a two-line change with measurable calibration benefit.

---

## Project Structure

```
dermascan/
├── app/
│   └── gradio_app.py             # Gradio demo (--demo_mode for HF Spaces)
├── configs/                      # Hydra YAML configs
│   ├── config.yaml               # Root config (composes all sub-configs)
│   ├── data/default.yaml         # Dataset, tokenizer, class names
│   ├── model/efficientnet_b3.yaml
│   ├── train/default.yaml        # LR, scheduler, loss, checkpointing
│   └── mlflow/default.yaml
├── src/
│   ├── data/
│   │   ├── prepare.py            # CSV merge, split, class weights
│   │   ├── generate_notes.py     # Claude Haiku synthetic note generation
│   │   ├── dataset.py            # SkinLesionDataset (image+note+metadata)
│   │   ├── datamodule.py         # Lightning DataModule
│   │   └── augmentations.py / hair_augmentation.py
│   ├── models/
│   │   ├── vision_encoder.py     # EfficientNet-B3 + projection
│   │   ├── text_encoder.py       # BioClinicalBERT + projection
│   │   ├── metadata_encoder.py   # MLP encoder
│   │   ├── fusion.py             # CrossAttentionFusion
│   │   └── multimodal_classifier.py
│   ├── training/
│   │   ├── lightning_module.py   # LightningModule (loss, metrics, schedule)
│   │   └── train_multimodal.py   # Hydra entry point
│   ├── inference/
│   │   ├── pipeline.py           # End-to-end inference (bytes → result dict)
│   │   └── explainability.py     # GradCAM · text attention · modality attribution
│   └── api/
│       ├── main.py               # FastAPI app (lifespan, /health, /predict)
│       └── schemas/__init__.py   # Pydantic request/response models
├── tests/
│   ├── conftest.py               # Shared fixtures (minimal_cfg, sample tensors)
│   └── unit/                     # 16 unit tests, 0 GPU required
├── .github/workflows/ci.yml      # Lint (ruff) + unit tests on push
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── MODEL_CARD.md
```

---

## License

MIT — see [LICENSE](LICENSE).

---

*Built as a portfolio project demonstrating production-grade ML engineering for clinical AI applications.*
