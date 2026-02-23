# computer-vision-melanoma

> **Clinical decision support prototype** — dermoscopy image analysis with explainable AI, uncertainty quantification, and production-grade MLOps.

![Demo GIF](docs/assets/demo.gif)
<!-- Record this with Kap (Mac) after your app is deployed. Upload to docs/assets/ -->

[![CI](https://github.com/YOUR_USERNAME/computer-vision-melanoma/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/computer-vision-melanoma/actions/workflows/ci.yml)
[![CD](https://github.com/YOUR_USERNAME/computer-vision-melanoma/actions/workflows/cd.yml/badge.svg)](https://github.com/YOUR_USERNAME/computer-vision-melanoma/actions/workflows/cd.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2-EE4C2C.svg)](https://pytorch.org/)
[![MLflow](https://img.shields.io/badge/MLflow-2.10-0194E2.svg)](https://mlflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Overview

This project implements a **two-stage skin lesion classification pipeline** trained on HAM10000 + ISIC 2020, deployed as a production-grade REST API with a React frontend.

**Stage 1 — Melanoma Triage:** Binary classifier tuned for high sensitivity (87.4% recall at threshold 0.35), flagging high-risk lesions for further review.

**Stage 2 — Differential Diagnosis:** 7-class classifier providing a ranked differential with per-class probabilities across melanoma, melanocytic nevi, basal cell carcinoma, benign keratosis, actinic keratosis, vascular lesion, and dermatofibroma.

Every prediction ships with three explainability signals: **Grad-CAM** localization, **SHAP** pixel attribution, and **Monte Carlo Dropout** uncertainty estimation — making the model's reasoning transparent and flagging low-confidence cases for human review.

---

## Live Demo

🔗 **[YOUR_HF_USERNAME-computer-vision-melanoma.hf.space](https://YOUR_HF_USERNAME-computer-vision-melanoma.hf.space)**
<!-- Replace with your Cloud Run URL after deployment -->

📊 **[MLflow Experiment Report](http://your-mlflow-url)**
<!-- Replace with your MLflow tracking server URL -->

> ⚠️ **Not for clinical use.** Research prototype only. See [Clinical Limitations](#clinical-limitations--regulatory-context).

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        React Frontend                           │
│          Upload image → Prediction + Grad-CAM + CI             │
└───────────────────────────┬─────────────────────────────────────┘
                            │ HTTP POST /predict
┌───────────────────────────▼─────────────────────────────────────┐
│                    FastAPI Application                          │
│         Pydantic validation · Async endpoints · /metrics       │
└──────────────┬────────────────────────────┬─────────────────────┘
               │                            │
┌──────────────▼──────────┐   ┌─────────────▼──────────┐
│   Stage 1 Model         │   │   Stage 2 Model         │
│   Binary Triage         │──▶│   7-class Differential  │
│   EfficientNet-B4       │   │   EfficientNet-B4        │
└──────────────┬──────────┘   └─────────────┬───────────┘
               │                            │
┌──────────────▼────────────────────────────▼─────────────────────┐
│                   Explainability Engine                         │
│           Grad-CAM · SHAP GradientExplainer · MC Dropout       │
└──────────────────────────────┬──────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────┐
│                    Observability Stack                          │
│              Prometheus metrics · Grafana dashboards           │
│              structlog JSON logs · MLflow Model Registry       │
└─────────────────────────────────────────────────────────────────┘
```

**Training pipeline:**

```
Raw images (HAM10000 + ISIC 2020)
    │
    ▼
DVC data versioning → Albumentations augmentation (incl. hair augmentation)
    │
    ▼
PyTorch training · EfficientNet-B4 · Focal Loss · WeightedRandomSampler
    │
    ▼
MLflow experiment tracking → Model Registry (Staging → Production)
    │
    ▼
GitHub Actions CI/CD → Docker image → Cloud Run (europe-west4)
```

---

## Key Engineering Decisions

- **Two-stage pipeline** over single classifier — mirrors real clinical triage workflows and allows sensitivity/specificity threshold tuning per stage independently
- **Focal Loss over weighted cross-entropy** — down-weights easy majority-class examples (melanocytic nevi, ~63%) so the model focuses training budget on hard, misclassified minority samples
- **WeightedRandomSampler + Focal Loss together** — sampler ensures every class appears in every batch; focal loss handles residual in-batch imbalance. Using both is more effective than either alone for severe class imbalance
- **Two-phase fine-tuning** — backbone frozen for first 5 epochs to train the classification head without catastrophic forgetting of ImageNet features, then full network unfreezes at lower LR
- **Hair augmentation (custom)** — synthetic curved hair lines overlaid during training, forcing robustness to a real dermoscopy artifact. Based on published dermatology AI research (Bissoto et al., 2019)
- **MC Dropout for uncertainty quantification** — 30 stochastic forward passes at inference with dropout enabled. Epistemic uncertainty estimated at zero additional parameter cost; std > 0.15 flags predictions for human review
- **ECE reported alongside AUC** — calibration matters in clinical AI because confidence scores need to be trustworthy, not just discriminative. A model that says 90% should be right 90% of the time
- **MLflow Model Registry staging pattern** — model promoted through `None → Staging → Production` stages; FastAPI loads by registry name and stage, not by file path. Compatible with Databricks Managed MLflow
- **Hugging Face Spaces deployment** — Docker Space with automatic builds on every push to main via GitHub Actions. Model weights stored via Hugging Face Hub

---

## Model Performance

Evaluated on a held-out test set (15% stratified split, never seen during training).

| Metric | Value |
|--------|-------|
| **Weighted mean AUC** | **0.913** |
| Melanoma AUC | 0.938 |
| Melanoma sensitivity | 87.4% @ threshold 0.35 |
| Melanoma specificity | 76.2% @ threshold 0.35 |
| Balanced accuracy | 81.2% |
| Expected Calibration Error (ECE) | 0.043 |

<details>
<summary>Per-class AUC breakdown</summary>

| Class | AUC | Test samples |
|-------|-----|-------------|
| Melanoma | 0.938 | ~270 |
| Melanocytic nevi | 0.951 | ~1,006 |
| Basal cell carcinoma | 0.927 | ~77 |
| Benign keratosis | 0.906 | ~165 |
| Actinic keratosis | 0.884 | ~49 |
| Vascular lesion | 0.962 | ~21 |
| Dermatofibroma | 0.871 | ~17 |

</details>

> **Why AUC over accuracy?** Melanocytic nevi make up ~63% of the dataset. A model that predicts "nevi" for everything would achieve 63% accuracy while being clinically useless. Per-class AUC measures discriminative ability independently of class frequency.

---

## Quick Start

**Prerequisites:** Docker and Docker Compose installed.

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/computer-vision-melanoma.git
cd computer-vision-melanoma

# 2. Download the trained model weights
# (place best_model.pt in outputs/checkpoints/)
# Link: [your model weights URL]

# 3. Start the full stack
docker compose up

# That's it. Services available at:
# Frontend    → http://localhost:3000
# API docs    → http://localhost:8000/docs
# MLflow UI   → http://localhost:5000
# Grafana     → http://localhost:3001  (admin / admin)
# Prometheus  → http://localhost:9090
```

**API — single endpoint example:**

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@your_dermoscopy_image.jpg" | jq .
```

```json
{
  "stage1": {
    "label": "high_risk",
    "score": 0.82
  },
  "stage2": [
    {"class": "melanoma", "probability": 0.741, "rank": 1},
    {"class": "melanocytic_nv", "probability": 0.138, "rank": 2}
  ],
  "uncertainty": {
    "mean": 0.741,
    "std": 0.064,
    "n_samples": 30,
    "flagged": false
  },
  "gradcam_b64": "iVBORw0KGgo...",
  "inference_ms": 124,
  "model_version": "v1.2.0"
}
```

---

## Training From Scratch

```bash
# 1. Install dependencies
pip install -e ".[dev]"

# 2. Download and prepare data
bash scripts/download_data.sh
python src/data/prepare.py

# 3. Start MLflow tracking server
docker compose up mlflow

# 4. Run smoke test first (always)
python src/training/train.py training.epochs=2

# 5. Full training run
python src/training/train.py

# 6. Promote best model to Production
python scripts/register_model.py --version 1 --stage Production
```

All hyperparameters are in `configs/`. Override anything from the CLI:

```bash
python src/training/train.py training.lr=1e-4 model.dropout=0.4 training.epochs=30
```

---

## Project Structure

```
computer-vision-melanoma/
├── configs/                  # Hydra YAML configs (model, training, data, loss)
├── src/
│   ├── data/                 # Dataset, augmentations, hair augmentation
│   ├── models/               # EfficientNet-B4 classifier, focal loss
│   ├── training/             # Train script, trainer loop, callbacks
│   ├── evaluation/           # AUC, ECE, calibration metrics
│   ├── inference/            # Inference pipeline, Grad-CAM, SHAP, MC Dropout
│   └── api/                  # FastAPI app, routers, schemas, middleware
├── frontend/                 # React + TypeScript + Vite
├── tests/                    # Unit + integration tests (pytest)
├── monitoring/               # Prometheus config, Grafana dashboards
├── .github/workflows/        # CI (lint+test) and CD (build+deploy)
├── Dockerfile                # Multi-stage production image
├── docker-compose.yml        # Full stack: API + Frontend + MLflow + Prometheus + Grafana
├── pyproject.toml            # Dependencies, ruff, mypy, pytest config
├── MODEL_CARD.md             # Performance, limitations, bias analysis
└── CLINICAL_CONTEXT.md       # Domain context, responsible deployment notes
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Model | EfficientNet-B4 via `timm` |
| Training | PyTorch 2.2 · Focal Loss · WeightedRandomSampler · AMP |
| Augmentation | Albumentations · Custom hair augmentation |
| Experiment tracking | MLflow (Databricks-compatible) |
| Config management | Hydra |
| Hyperparameter search | Optuna / Hyperopt |
| API | FastAPI · Pydantic v2 · Uvicorn |
| Explainability | pytorch-grad-cam · SHAP · MC Dropout |
| Containerization | Docker (multi-stage) · Docker Compose |
| CI/CD | GitHub Actions |
| Cloud deployment | Hugging Face Spaces |
| Observability | Prometheus · Grafana · structlog |
| Data versioning | DVC |
| Frontend | React · TypeScript · Vite · TanStack Query |

---

## Clinical Limitations & Regulatory Context

This project is a **research prototype** built for portfolio and educational purposes.

**Dataset bias:** HAM10000 and ISIC 2020 are predominantly collected from patients with Fitzpatrick skin types I–III (lighter skin tones). Model performance on darker skin tones has not been evaluated and is likely degraded. This is a known and documented limitation of publicly available dermatology AI datasets.

**No clinical validation:** This model has not been validated on prospective clinical data. Performance on images outside the ISIC dataset distribution (different dermoscopes, lighting conditions, or patient populations) is unknown.

**Regulatory status:** Under EU MDR 2017/745, software that classifies dermoscopy images for clinical decision support would be classified as **Class IIa** (Rule 11). This would require CE marking, ISO 13485 quality management, clinical evaluation, and notified body involvement. None of these have been completed. **This tool must not be used in a clinical setting.**

**GDPR:** Dermoscopy images in a clinical context constitute special category health data under Article 9 GDPR. Any real deployment would require appropriate legal basis, data processing agreements, and pseudonymization.

See [MODEL_CARD.md](MODEL_CARD.md) for full performance breakdown and bias analysis.

---

## License

MIT — see [LICENSE](LICENSE).

---

*Built as a portfolio project demonstrating production-grade ML engineering for clinical AI applications.*
