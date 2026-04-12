#!/bin/bash
set -e

# Wrapper to execute the pipeline on the tiny dev subset rather than the
# full processed dataset.  This is useful for quick iteration when you don't
# want to download the entire training set.

echo "=== Melanoma Detection Pipeline - DEV SUBSET ==="
echo "Starting dev pipeline orchestration..."

# Set script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Install deps (same as normal pipeline)
echo "Installing Python requirements..."
pip install --no-deps -r "$PROJECT_ROOT/requirements.txt" || {
    echo "Warning: failed to install requirements, continuing anyway."
}

# Prepare directories
echo "Setting up directories..."
# raw data for dev subset should live under data/dev/raw (not data/raw/dev)
mkdir -p "$PROJECT_ROOT/data/dev/raw/isic2020/images"
mkdir -p "$PROJECT_ROOT/data/dev/raw/ham10000/images"
# processed output is going into the regular processed folder under a
# `dev` subdirectory so it sits alongside the full dataset outputs.
mkdir -p "$PROJECT_ROOT/data/processed/dev"
mkdir -p "$PROJECT_ROOT/models"
mkdir -p "$PROJECT_ROOT/logs/dev"

# Step 1: create dev subset (will populate data/dev/ ...)
echo ""
echo "Step 1: Creating development subset..."
python "$PROJECT_ROOT/src/data/create_dev_subset.py" 2>&1 | tee -a "$PROJECT_ROOT/logs/dev/create_dev_subset.log"

# Step 2: download images (only those needed by dev subset)
echo ""
echo "Step 2: Downloading dev images..."
# we want the downloads to land under data/dev/raw rather than data/raw/dev
DEV_RAW="$PROJECT_ROOT/data/dev/raw"
mkdir -p "$DEV_RAW/isic2020/images" "$DEV_RAW/ham10000/images"
python "$PROJECT_ROOT/src/data/download_images.py" \
    --csv "$PROJECT_ROOT/data/dev/isic2020/ISIC_2020_to_download.csv" \
    --ham_csv "$PROJECT_ROOT/data/dev/ham10000/HAM10000_to_download.csv" \
    --output-dir "$DEV_RAW/isic2020/images" \
    2>&1 | tee -a "$PROJECT_ROOT/logs/dev/download_images.log"
# the ham10000 downloader ignores output-dir, so run separately
python "$PROJECT_ROOT/src/data/download_images.py" \
    --ham_csv "$PROJECT_ROOT/data/dev/ham10000/HAM10000_to_download.csv" \
    --output-dir "$DEV_RAW/ham10000/images" \
    2>&1 | tee -a "$PROJECT_ROOT/logs/dev/download_images.log"

# Step 3: prepare processed data from dev directory; write into
# data/processed/dev so that the full corpus and the dev subset share a
# common parent directory.
# Prepare dev/raw contents so that prepare.py can read them using the
# usual filenames.  create_dev_subset writes *_dev.csv files, so we copy
# them into raw/ with the expected names.
echo ""
echo "Step 3: Preparing processed dev data..."
# copy metadata into raw location
cp "$PROJECT_ROOT/data/dev/ham10000/HAM10000_metadata_dev.csv" \
   "$PROJECT_ROOT/data/dev/raw/HAM10000_metadata.csv" 2>/dev/null || true
cp "$PROJECT_ROOT/data/dev/isic2020/ISIC_2020_GroundTruth_dev.csv" \
   "$PROJECT_ROOT/data/dev/raw/ISIC_2020_Training_GroundTruth.csv" 2>/dev/null || true

python "$PROJECT_ROOT/src/data/prepare.py" --data_dir "$PROJECT_ROOT/data/dev" \
    2>&1 | tee -a "$PROJECT_ROOT/logs/dev/prepare.log"
# move output into centralized processed/dev
mv "$PROJECT_ROOT/data/dev/processed" "$PROJECT_ROOT/data/processed/dev"

# Step 4: train on dev processed data
echo ""
echo "Step 4: Training model on dev set..."
python "$PROJECT_ROOT/src/training/train.py" \
    paths.data_dir=data/processed/dev training.epochs=2 \
    2>&1 | tee -a "$PROJECT_ROOT/logs/dev/train.log"

# Step 5: evaluate on dev processed data
echo ""
echo "Step 5: Evaluating dev model..."
python "$PROJECT_ROOT/src/evaluation/evaluate.py" \
    --model-dir "$PROJECT_ROOT/models" \
    --eval-dir "$PROJECT_ROOT/data/processed/dev" \
    --output-dir "$PROJECT_ROOT/logs/dev" \
    2>&1 | tee -a "$PROJECT_ROOT/logs/dev/evaluate.log"

# Done

echo ""
echo "=== Dev Pipeline Complete ==="
echo "Logs and results saved to: $PROJECT_ROOT/logs/dev"