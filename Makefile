# Makefile for dermascan multimodal project

.PHONY: help install dev-install test lint format train serve clean docker-build docker-run

# Default target
help:
	@echo "Available targets:"
	@echo "  install      - Install production dependencies"
	@echo "  dev-install  - Install development dependencies"
	@echo "  test         - Run tests"
	@echo "  lint         - Run linting"
	@echo "  format       - Format code"
	@echo "  train        - Train the model"
	@echo "  serve        - Start the API server"
	@echo "  gradio       - Start Gradio demo"
	@echo "  clean        - Clean build artifacts"
	@echo "  docker-build - Build Docker image"
	@echo "  docker-run   - Run Docker container"

# Install dependencies
install:
	pip install -e .

dev-install:
	pip install -e ".[dev]"

# Testing and quality
test:
	pytest tests/ -v --cov=src --cov-report=html

lint:
	ruff check src/ tests/

format:
	ruff format src/ tests/

# Training
train:
	python src/training/train_multimodal.py

train-legacy:
	python src/training/train.py

# Serving
serve:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

gradio:
	python src/inference/gradio_demo.py

# Cleanup
clean:
	rm -rf outputs/
	rm -rf __pycache__/
	rm -rf .pytest_cache/
	rm -rf *.egg-info/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

# Docker
docker-build:
	docker build -t dermascan-multimodal .

docker-run:
	docker run -p 8000:8000 -p 7860:7860 dermascan-multimodal