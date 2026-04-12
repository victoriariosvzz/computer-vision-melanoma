#!/bin/bash
set -e

echo "=== Melanoma Detection Pipeline - Dev Data ==="
echo "Starting pipeline orchestration..."

# Set script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Install Python dependencies (ensures packages like timm are available)
echo "Installing Python requirements..."
# --no-deps because we rely on the project's dependency resolver;
# requirements.txt already pins everything.
pip install --no-deps -r "$PROJECT_ROOT/requirements.txt" || {
    echo "Warning: failed to install requirements, continuing anyway."
}

# Create necessary directories
echo "Setting up directories..."
mkdir -p "$PROJECT_ROOT/data/raw"
mkdir -p "$PROJECT_ROOT/data/processed"
mkdir -p "$PROJECT_ROOT/data/dev"
mkdir -p "$PROJECT_ROOT/models"
mkdir -p "$PROJECT_ROOT/logs"

# Step 1: Create dev subset
echo ""
echo "Step 1: Creating development subset..."
python "$PROJECT_ROOT/src/data/create_dev_subset.py" 2>&1 | tee -a "$PROJECT_ROOT/logs/create_dev_subset.log"

# Step 2: Download images listed in dev subset
echo ""
echo "Step 2: Downloading images for dev subset..."
python "$PROJECT_ROOT/src/data/download_images.py" --csv "$PROJECT_ROOT/data/dev/isic2020/ISIC_2020_to_download.csv" --ham_csv "$PROJECT_ROOT/data/dev/ham10000/HAM10000_to_download.csv" 2>&1 | tee -a "$PROJECT_ROOT/logs/download_images.log"

# Step 3: Prepare processed data
echo ""
echo "Step 3: Preparing processed data..."
python "$PROJECT_ROOT/src/data/prepare.py" 2>&1 | tee -a "$PROJECT_ROOT/logs/prepare.log"
 
# Step 4: Train model
echo ""
echo "Step 4: Training model..."
# run the training script directly (keeps command style consistent with other steps)
python "$PROJECT_ROOT/src/training/train.py" training.epochs=2 2>&1 | tee -a "$PROJECT_ROOT/logs/train.log"

echo "Step 5: Evaluating model..."
python "$PROJECT_ROOT/src/evaluation/evaluate.py" --model-dir "$PROJECT_ROOT/models" --eval-dir "$PROJECT_ROOT/data/processed" --output-dir "$PROJECT_ROOT/logs" 2>&1 | tee -a "$PROJECT_ROOT/logs/evaluate.log"

# Done
echo ""
echo "=== Pipeline Complete ==="
echo "Logs and results saved to: $PROJECT_ROOT/logs"
