# DermaScan — Repository Structure

```
dermascan/
│
├── .github/
│   └── workflows/
│       ├── ci.yml                  # Lint + test + type check on every PR
│       └── cd.yml                  # Build Docker image + deploy on merge to main
│
├── configs/                        # Hydra configuration files (YAML)
│   ├── config.yaml                 # Root config, composes all sub-configs
│   ├── data/
│   │   └── default.yaml            # Paths, splits, image size
│   ├── model/
│   │   └── efficientnet_b4.yaml    # Backbone, dropout, num_classes
│   ├── training/
│   │   └── default.yaml            # LR, epochs, batch size, scheduler
│   └── loss/
│       └── focal.yaml              # Loss type, gamma, alpha
│
├── data/                           # NOT committed to git (tracked by DVC)
│   ├── raw/                        # Original downloaded datasets
│   │   ├── HAM10000_images_part1/
│   │   ├── HAM10000_images_part2/
│   │   ├── HAM10000_metadata.csv
│   │   └── ISIC_2020_Training_JPEG/
│   ├── processed/                  # Resized, split, normalized metadata
│   │   ├── train.csv
│   │   ├── val.csv
│   │   └── test.csv
│   └── data.dvc                    # DVC pointer file — this IS committed to git
│
├── src/
│   ├── __init__.py
│   │
│   ├── data/                       # Everything data-related
│   │   ├── __init__.py
│   │   ├── prepare.py              # Download, merge, split datasets
│   │   ├── dataset.py              # PyTorch Dataset class
│   │   ├── augmentations.py        # Albumentations transforms
│   │   └── hair_augmentation.py    # Custom domain-specific transform
│   │
│   ├── models/                     # Model definitions
│   │   ├── __init__.py
│   │   ├── classifier.py           # EfficientNet-B4 wrapper (stage 1 + 2)
│   │   └── focal_loss.py           # Focal loss implementation
│   │
│   ├── training/                   # Training loop and utilities
│   │   ├── __init__.py
│   │   ├── train.py                # Main training script (Hydra entry point)
│   │   ├── trainer.py              # Trainer class (train loop, val loop)
│   │   └── callbacks.py            # Early stopping, checkpoint saving
│   │
│   ├── evaluation/                 # Metrics and evaluation
│   │   ├── __init__.py
│   │   ├── evaluate.py             # Full evaluation script
│   │   └── metrics.py              # AUC, ECE, balanced accuracy, etc.
│   │
│   ├── inference/                  # Inference pipeline (used by API)
│   │   ├── __init__.py
│   │   ├── pipeline.py             # End-to-end: image bytes → prediction
│   │   ├── preprocessing.py        # Image loading + val transforms
│   │   └── explainability.py       # Grad-CAM, SHAP, MC Dropout
│   │
│   └── api/                        # FastAPI application
│       ├── __init__.py
│       ├── main.py                 # App factory, lifespan, router registration
│       ├── routers/
│       │   ├── predict.py          # POST /predict
│       │   ├── explain.py          # POST /explain (on-demand SHAP)
│       │   ├── health.py           # GET /health, GET /ready
│       │   └── feedback.py         # POST /feedback
│       ├── schemas/
│       │   ├── predict.py          # Request/response Pydantic models
│       │   └── feedback.py
│       ├── dependencies.py         # FastAPI Depends: get_model(), get_settings()
│       └── middleware/
│           └── metrics.py          # Prometheus instrumentation
│
├── frontend/                       # React + TypeScript + Vite
│   ├── src/
│   │   ├── components/
│   │   │   ├── ImageUploader.tsx
│   │   │   ├── TriageResult.tsx
│   │   │   ├── ClassProbabilities.tsx
│   │   │   ├── GradCAMViewer.tsx
│   │   │   └── UncertaintyChart.tsx
│   │   ├── hooks/
│   │   │   └── usePrediction.ts    # React Query hook wrapping POST /predict
│   │   ├── api/
│   │   │   └── client.ts           # Axios instance, typed API calls
│   │   ├── types/
│   │   │   └── prediction.ts       # TypeScript types mirroring Pydantic schemas
│   │   ├── App.tsx
│   │   └── main.tsx
│   ├── package.json
│   ├── tsconfig.json
│   ├── vite.config.ts
│   └── Dockerfile
│
├── tests/
│   ├── unit/
│   │   ├── test_dataset.py         # Dataset loading, transforms
│   │   ├── test_metrics.py         # AUC, ECE calculations
│   │   └── test_preprocessing.py  # Image preprocessing pipeline
│   └── integration/
│       ├── test_predict_endpoint.py    # POST /predict with real image
│       ├── test_health_endpoint.py     # GET /health
│       └── test_feedback_endpoint.py   # POST /feedback
│
├── monitoring/
│   ├── prometheus.yml              # Scrape config: scrape api:8000/metrics
│   └── grafana/
│       └── dashboards/
│           └── dermascan.json      # Pre-built Grafana dashboard (importable)
│
├── notebooks/                      # EDA only — not part of the pipeline
│   └── 01_eda.ipynb                # Class distribution, sample images, stats
│
├── scripts/
│   ├── download_data.sh            # Downloads HAM10000 + ISIC 2020
│   └── register_model.py          # Promotes MLflow model to Production stage
│
├── Dockerfile                      # Multi-stage build for the API
├── docker-compose.yml              # API + Frontend + MLflow + Prometheus + Grafana
├── docker-compose.dev.yml          # Dev overrides: volume mounts, hot reload
├── .dockerignore
├── .dvcignore
├── .gitignore
├── pyproject.toml                  # Single config file: ruff, mypy, pytest, deps
├── requirements.txt                # Pinned production dependencies
├── requirements-dev.txt            # Dev dependencies: pytest, ruff, mypy, httpx
│
├── README.md                       # Live demo GIF, architecture diagram, setup
├── MODEL_CARD.md                   # Google model card format
└── CLINICAL_CONTEXT.md             # Domain context, limitations, EU MDR note
```
