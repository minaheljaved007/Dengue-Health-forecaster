"""
tune.py  —  FR-8/9

Optuna tunes: cell type, hidden size, layers, dropout, LR, batch size.
Every trial is logged to MLflow (params + val loss + epochs run).

Usage:
    python tune.py                  # ~20 trials (PRD default)
    python tune.py --n-trials 5     # quick local smoke test, do this FIRST
"""
import argparse

import mlflow
import numpy as np
import optuna
import pandas as pd
import torch
from torch.utils.data import DataLoader

from common import (
    WindowDataset, SeqForecaster, fit, chronological_split,
    engineer_features, make_windows, StandardScalerNP,
)

EXPERIMENT_NAME = "dengue-admissions-forecaster"
MAX_EPOCHS_PER_TRIAL = 60
PATIENCE = 8


def load_split_scaled():
    daily = pd.read_csv("data/processed/daily.csv", parse_dates=["date"])
    daily, feature_cols = engineer_features(daily)
    X, y, meta = make_windows(daily, feature_cols)
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = chronological_split(X, y, meta)

    scaler = StandardScalerNP().fit(X_tr)
    X_tr, X_val, X_te = scaler.transform(X_tr), scaler.transform(X_val), scaler.transform(X_te)
    return (X_tr, y_tr), (X_val, y_val), (X_te, y_te), feature_cols, scaler


def make_objective(train_set, val_set, n_features, device):
    (X_tr, y_tr), (X_val, y_val) = train_set, val_set

    def objective(trial: optuna.Trial):
        cell_type = trial.suggest_categorical("cell_type", ["lstm", "gru"])
        hidden_size = trial.suggest_categorical("hidden_size", [32, 64, 128])
        num_layers = trial.suggest_int("num_layers", 1, 2)
        dropout = trial.suggest_float("dropout", 0.0, 0.5)
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])

        train_loader = DataLoader(WindowDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(WindowDataset(X_val, y_val), batch_size=batch_size, shuffle=False)

        model = SeqForecaster(n_features, cell_type, hidden_size, num_layers, dropout).to(device)

        with mlflow.start_run(nested=True):
            mlflow.log_params({
                "cell_type": cell_type, "hidden_size": hidden_size, "num_layers": num_layers,
                "dropout": dropout, "lr": lr, "batch_size": batch_size,
            })
            model, history, best_val = fit(
                model, train_loader, val_loader, device,
                lr=lr, max_epochs=MAX_EPOCHS_PER_TRIAL, patience=PATIENCE,
            )
            mlflow.log_metric("best_val_loss", best_val)
            mlflow.log_metric("epochs_run", len(history["train_loss"]))

        return best_val

    return objective


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-trials", type=int, default=20)
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}")
     # app/tuning both CPU and GPU

    mlflow.set_experiment(EXPERIMENT_NAME)
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te), feature_cols, _ = load_split_scaled()
    n_features = X_tr.shape[-1]
    print(f"Train/val/test windows: {len(X_tr)}/{len(X_val)}/{len(X_te)}, features: {n_features}")

    objective = make_objective((X_tr, y_tr), (X_val, y_val), n_features, device)

    with mlflow.start_run(run_name="optuna_search"):
        mlflow.log_param("n_trials", args.n_trials)
        mlflow.log_param("n_features", n_features)
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=args.n_trials)

        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_trial_val_loss", study.best_value)

    print("\nBest trial:")
    print(f"  val loss: {study.best_value:.4f}")
    print(f"  params:   {study.best_params}")
    print("\nCopy these into train_final.py's BEST_CONFIG, then run train_final.py.")
    print(f"Inspect every trial in the MLflow UI: mlflow ui  (experiment: {EXPERIMENT_NAME})")


if __name__ == "__main__":
    main()
