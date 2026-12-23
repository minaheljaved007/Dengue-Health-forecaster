"""
load_from_mlflow.py  —  viva reload script (FR-11)

Reloads the registered model straight from the MLflow tracking store
(not from models/model.pt) and runs one live prediction, to prove in
the viva that MLflow is the actual source of truth, not just a log.

Usage:
    python load_from_mlflow.py --district Dhaka
    python load_from_mlflow.py --district Dhaka --version 1   # pin a version
"""
import argparse

import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd

from common import engineer_features, make_windows, StandardScalerNP, predict_counts

MODEL_NAME = "dengue_forecaster"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--district", required=True)
    ap.add_argument("--version", default=None, help="Registry version; defaults to latest")
    args = ap.parse_args()

    uri = f"models:/{MODEL_NAME}/{args.version}" if args.version else f"models:/{MODEL_NAME}/latest"
    print(f"Loading {uri} from the MLflow registry...")
    model = mlflow.pytorch.load_model(uri)
    model.eval()

    daily = pd.read_csv("data/processed/daily.csv", parse_dates=["date"])
    daily, feature_cols = engineer_features(daily)
    sub = daily[daily["district"] == args.district]
    if sub.empty:
        raise SystemExit(f"District '{args.district}' not found. "
                          f"Options: {sorted(daily['district'].unique())}")

    X, y, meta = make_windows(sub, feature_cols)
    if len(X) == 0:
        raise SystemExit(f"Not enough contiguous days for {args.district} to build one window.")

    # Fit a scaler fresh here for a standalone demo; train_final.py's saved
    # scaler (models/scaler_mean.npy / scaler_std.npy) is what the app uses.
    scaler = StandardScalerNP().fit(X)
    X_s = scaler.transform(X)

    pred_counts = predict_counts(model, X_s[-1:], device="cpu")[0]
    last_date = pd.Timestamp(meta[-1][1])

    print(f"\nDistrict: {args.district}")
    print(f"Last observed window ending: {last_date.date()}")
    print("7-day forecast (admissions, rounded):")
    for i, v in enumerate(pred_counts, start=1):
        day = last_date + pd.Timedelta(days=i)
        print(f"  {day.date()}: {max(0, round(float(v)))}")


if __name__ == "__main__":
    main()
