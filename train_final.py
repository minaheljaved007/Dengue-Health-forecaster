"""
train_final.py  —  FR-10/11

Retrains the best Optuna config on train+val-aware schedule, evaluates on
the held-out test split, logs test MAE/RMSE vs. the repeat-last-day
baseline, the loss curve, and the model itself to MLflow. Also saves a
plain .pt checkpoint + the feature scaler + feature column list to
models/ so the Flask app can load it without needing an MLflow server.

>>> After tune.py prints the best params, paste them into BEST_CONFIG. <<<
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from common import (
    WindowDataset, SeqForecaster, fit, chronological_split,
    engineer_features, make_windows, StandardScalerNP,
    repeat_last_day_baseline, mae, rmse, predict_counts, INPUT_WINDOW, OUTPUT_HORIZON,
)

EXPERIMENT_NAME = "dengue-admissions-forecaster"
MODELS_DIR = "models"

# <<< PASTE tune.py's study.best_params here >>>
BEST_CONFIG = {
    "cell_type": "gru",
    "hidden_size": 32,
    "num_layers": 2,
    "dropout": 0.22007624686980065,
    "lr": 0.00017541893487450815,
    "batch_size": 64,
}
MAX_EPOCHS = 150
PATIENCE = 15


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
    print("Training device:", device)
    daily = pd.read_csv("data/processed/daily.csv", parse_dates=["date"])
    daily, feature_cols = engineer_features(daily)
    X, y, meta = make_windows(daily, feature_cols)
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = chronological_split(X, y, meta)

    scaler = StandardScalerNP().fit(X_tr)
    X_tr_s, X_val_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_val), scaler.transform(X_te)
    n_features = X_tr_s.shape[-1]

    train_loader = DataLoader(WindowDataset(X_tr_s, y_tr), batch_size=BEST_CONFIG["batch_size"], shuffle=True)
    val_loader = DataLoader(WindowDataset(X_val_s, y_val), batch_size=BEST_CONFIG["batch_size"], shuffle=False)

    model = SeqForecaster(
        n_features, BEST_CONFIG["cell_type"], BEST_CONFIG["hidden_size"],
        BEST_CONFIG["num_layers"], BEST_CONFIG["dropout"],
    ).to(device)

    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name="final_train"):
        mlflow.log_params(BEST_CONFIG)
        mlflow.log_param("n_features", n_features)
        mlflow.log_param("input_window", INPUT_WINDOW)
        mlflow.log_param("output_horizon", OUTPUT_HORIZON)

        model, history, best_val = fit(
            model, train_loader, val_loader, device,
            lr=BEST_CONFIG["lr"], max_epochs=MAX_EPOCHS, patience=PATIENCE,
        )
        mlflow.log_metric("best_val_loss", best_val)

        # --- test evaluation: model vs. repeat-last-day baseline, on real counts ---
        pred_counts = predict_counts(model, X_te_s, device)
        last_step_log_admissions = X_te_s[:, -1, 0]  # channel 0 = log_admissions
        # undo scaling for that one channel to get back to log1p(counts)
        ch0_mean = scaler.mean_[0, 0, 0]
        ch0_std = scaler.std_[0, 0, 0]
        last_log_admissions_unscaled = last_step_log_admissions * ch0_std + ch0_mean
        baseline_counts = repeat_last_day_baseline(last_log_admissions_unscaled)

        model_mae, model_rmse = mae(y_te, pred_counts), rmse(y_te, pred_counts)
        base_mae, base_rmse = mae(y_te, baseline_counts), rmse(y_te, baseline_counts)
        best_epoch = int(np.argmin(history["val_loss"]))

        metrics = {
            "test_mae": float(model_mae),
            "test_rmse": float(model_rmse),
            "baseline_mae": float(base_mae),
            "baseline_rmse": float(base_rmse),
            "best_config": BEST_CONFIG,
            "input_window": INPUT_WINDOW,
            "output_horizon": OUTPUT_HORIZON,
            "best_epoch": best_epoch,
        }
        os.makedirs(MODELS_DIR, exist_ok=True)
        with open(os.path.join(MODELS_DIR, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        mlflow.log_metrics({
            "test_mae": model_mae, "test_rmse": model_rmse,
            "baseline_mae": base_mae, "baseline_rmse": base_rmse,
        })

        print(f"Model  -> MAE: {model_mae:.2f}  RMSE: {model_rmse:.2f}")
        print(f"Baseline(repeat-last-day) -> MAE: {base_mae:.2f}  RMSE: {base_rmse:.2f}")
        if model_mae < base_mae:
            print("Model beats the baseline on MAE.")
        else:
            print("[!] Model does NOT beat the baseline on MAE — report honestly in the viva, "
                  "check loss curve below for overfitting / underfitting.")

        # --- loss curve, with overfitting point marked (viva readiness map) ---
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(history["train_loss"], label="train loss")
        ax.plot(history["val_loss"], label="val loss")
        ax.axvline(best_epoch, color="gray", linestyle="--", label=f"best epoch ({best_epoch})")
        ax.set_xlabel("epoch"); ax.set_ylabel("Huber loss (log1p counts)")
        ax.set_title("Training vs. validation loss")
        ax.legend()
        fig.tight_layout()
        loss_curve_path = os.path.join(MODELS_DIR, "loss_curve.png")
        os.makedirs(MODELS_DIR, exist_ok=True)
        fig.savefig(loss_curve_path, dpi=120)
        mlflow.log_artifact(loss_curve_path)

        # --- log the model to MLflow registry + a plain checkpoint for the app ---
        mlflow.pytorch.log_model(
    model,
    name="model",
    registered_model_name="dengue_forecaster",
    serialization_format="pickle",
)
        torch.save({
            "state_dict": model.state_dict(),
            "config": BEST_CONFIG,
            "n_features": n_features,
        }, os.path.join(MODELS_DIR, "model.pt"))
        np.save(os.path.join(MODELS_DIR, "scaler_mean.npy"), scaler.mean_)
        np.save(os.path.join(MODELS_DIR, "scaler_std.npy"), scaler.std_)
        with open(os.path.join(MODELS_DIR, "feature_cols.json"), "w") as f:
            json.dump(feature_cols, f)

        print(f"\nSaved model + scaler + feature list to {MODELS_DIR}/ "
              f"(the Flask app loads from here, CPU-only, no MLflow server needed at serve time).")


if __name__ == "__main__":
    main()
