"""
scripts/register_model.py
--------------------------
Promotes an MLflow model version to a target stage.

Usage:
    python scripts/register_model.py --version 1 --stage Production
    python scripts/register_model.py --version 2 --stage Staging
"""

import argparse
import mlflow
from mlflow.tracking import MlflowClient


def promote(version: int, stage: str, tracking_uri: str) -> None:
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    client.transition_model_version_stage(
        name="dermascan",
        version=version,
        stage=stage,
        archive_existing_versions=True,  # archives any current Production model
    )
    print(f"Model version {version} promoted to {stage}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--stage", type=str, default="Production",
                        choices=["Staging", "Production", "Archived"])
    parser.add_argument("--tracking-uri", type=str, default="http://localhost:5000")
    args = parser.parse_args()
    promote(args.version, args.stage, args.tracking_uri)
