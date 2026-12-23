"""Create models/metrics.json from an already-saved model and manual metrics.

This utility does not train or evaluate a model. Enter the four test metrics from
train_final.py's existing terminal output and the best-epoch index from the
saved loss-curve legend.
"""
import json
import math
import os

import torch

from common import INPUT_WINDOW, OUTPUT_HORIZON

MODELS_DIR = "models"


def read_metric(label: str) -> float:
    while True:
        try:
            value = float(input(f"{label}: ").strip())
        except ValueError:
            print("Enter a numeric value.")
            continue
        if math.isfinite(value):
            return value
        print("Enter a finite numeric value.")


def read_best_epoch() -> int:
    while True:
        try:
            value = int(input("Best epoch index (as shown in loss_curve.png): ").strip())
        except ValueError:
            print("Enter the integer epoch index shown in the loss-curve legend.")
            continue
        if value >= 0:
            return value
        print("The epoch index must be zero or greater.")


def main() -> None:
    checkpoint_path = os.path.join(MODELS_DIR, "model.pt")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Existing checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config")
    if not isinstance(config, dict):
        raise ValueError(f"Checkpoint has no saved config dictionary: {checkpoint_path}")

    print("Using the existing model checkpoint; no training will run.")
    print("Saved architecture/hyperparameters:", json.dumps(config, indent=2))
    print(f"Input window: {INPUT_WINDOW} days; output horizon: {OUTPUT_HORIZON} days")
    print("Enter the four metrics from the previous train_final.py terminal output.")

    metrics = {
        "test_mae": read_metric("Test MAE"),
        "test_rmse": read_metric("Test RMSE"),
        "baseline_mae": read_metric("Baseline MAE"),
        "baseline_rmse": read_metric("Baseline RMSE"),
        "best_config": config,
        "input_window": INPUT_WINDOW,
        "output_horizon": OUTPUT_HORIZON,
        "best_epoch": read_best_epoch(),
    }

    os.makedirs(MODELS_DIR, exist_ok=True)
    output_path = os.path.join(MODELS_DIR, "metrics.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Wrote {output_path}; no training was performed.")


if __name__ == "__main__":
    main()
