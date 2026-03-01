#!/bin/bash
# scripts/download_data.sh
# Downloads HAM10000 and ISIC 2020 datasets via Kaggle API.
# Prerequisites: kaggle CLI installed and ~/.kaggle/kaggle.json configured.
#
# Usage:
#   bash scripts/download_data.sh

set -e

DATA_DIR="data/raw"
mkdir -p "$DATA_DIR"

echo "Downloading HAM10000..."
kaggle datasets download -d kmader/skin-lesion-analysis-toward-melanoma-detection \
  -p "$DATA_DIR" --unzip

echo "Downloading ISIC 2020..."
kaggle competitions download -c siim-isic-melanoma-classification \
  -p "$DATA_DIR" --unzip

echo "Done. Raw data in $DATA_DIR"
echo "Next: python src/data/prepare.py"
