"""
app.py  —  FR-12/13/14

Flask + Jinja2 web app (replaces the originally-proposed Streamlit UI).
Inference only, CPU-only, never retrains. Loads model.pt + scaler +
feature list from models/ and admissions/weather history from
data/processed/daily.csv at startup; serves forecasts from those.

Routes:
    GET  /                  -> the dashboard shell (risk map + list + detail panel)
    GET  /api/districts     -> list of districts
    GET  /api/overview       -> per-district summary + risk tier, for the map/list
    GET  /api/forecast      -> one district's {observed, forecast, rise_flag, telemetry}
    GET  /api/loss-curve   -> the saved training/validation loss-curve PNG
"""
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from flask import Flask, jsonify, render_template, request, send_from_directory

from common import SeqForecaster, engineer_features, INPUT_WINDOW, OUTPUT_HORIZON

APP_VERSION = "1.0.0"
ENV_BADGE = os.environ.get("APP_ENV", "STAGING").upper()  # set APP_ENV=PROD on the deploy platform
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")
RISE_THRESHOLD = 1.10   # >10% above trailing 7-day mean -> "critical" tier
WATCH_THRESHOLD = 1.0   # at/above trailing mean but under RISE_THRESHOLD -> "watch" tier

app = Flask(__name__)

# --------------------------------------------------------------------------
# Load everything ONCE at startup (CPU-only, inference-only — PRD Sec. 5)
# --------------------------------------------------------------------------
_load_status = {"state": "OK", "detail": ""}

try:
    with open(os.path.join(MODELS_DIR, "feature_cols.json")) as f:
        FEATURE_COLS = json.load(f)
    ckpt = torch.load(os.path.join(MODELS_DIR, "model.pt"), map_location="cpu", weights_only=False)
    CONFIG = ckpt["config"]
    MODEL = SeqForecaster(
        ckpt["n_features"], CONFIG["cell_type"], CONFIG["hidden_size"],
        CONFIG["num_layers"], CONFIG["dropout"],
    )
    MODEL.load_state_dict(ckpt["state_dict"])
    MODEL.eval()

    SCALER_MEAN = np.load(os.path.join(MODELS_DIR, "scaler_mean.npy"))
    SCALER_STD = np.load(os.path.join(MODELS_DIR, "scaler_std.npy"))

    DAILY = pd.read_csv(os.path.join(DATA_DIR, "processed", "daily.csv"), parse_dates=["date"])
    DAILY, _ = engineer_features(DAILY)
    DISTRICTS = sorted(DAILY["district"].unique().tolist())
except Exception as e:  # noqa: BLE001 — surface any load failure in the UI's status bar
    _load_status = {"state": "ERR", "detail": str(e)}
    MODEL = None
    DISTRICTS = []


def run_forecast(district: str, as_of: str | None):
    """Shared by /api/forecast (one district, full detail) and /api/overview
    (every district, summarized). Returns (result_dict, error_dict_or_None)."""
    t0 = time.perf_counter()

    if district not in DISTRICTS:
        return None, {"status": "ERR", "detail": f"unknown district '{district}'"}

    sub = DAILY[DAILY["district"] == district].sort_values("date")
    if as_of:
        sub = sub[sub["date"] <= pd.Timestamp(as_of)]

    complete_rows = sub.dropna(subset=FEATURE_COLS)
    if complete_rows.empty:
        return None, {
            "status": "WARN",
            "detail": "no date has complete model input features for this district.",
        }

    last_complete_date = complete_rows["date"].max()
    sub = sub[sub["date"] <= last_complete_date]
    if len(sub) < INPUT_WINDOW:
        return None, {
            "status": "WARN",
            "detail": (
                f"only {len(sub)} days of history are available through "
                f"{last_complete_date:%Y-%m-%d}; need {INPUT_WINDOW}."
            ),
        }

    window = sub.tail(INPUT_WINDOW)
    rows_with_gaps = window[FEATURE_COLS].isna().any(axis=1)
    if rows_with_gaps.any():
        gap_dates = ", ".join(window.loc[rows_with_gaps, "date"].dt.strftime("%Y-%m-%d"))
        return None, {
            "status": "WARN",
            "detail": (
                f"missing model input features within the {INPUT_WINDOW}-day window "
                f"ending {last_complete_date:%Y-%m-%d} on: {gap_dates}."
            ),
        }

    x = window[FEATURE_COLS].values.astype(np.float32)[None, ...]
    x_scaled = (x - SCALER_MEAN) / SCALER_STD

    with torch.no_grad():
        pred_log = MODEL(torch.from_numpy(x_scaled).float()).numpy()[0]
    forecast_counts = np.maximum(0, np.expm1(pred_log))

    last_date = window["date"].max()
    forecast_dates = [(last_date + pd.Timedelta(days=i)).strftime("%Y-%m-%d")
                       for i in range(1, OUTPUT_HORIZON + 1)]

    last_7_observed = window["admissions"].tail(7).to_numpy()
    trailing_mean = float(last_7_observed.mean()) if len(last_7_observed) else 0.0
    forecast_mean = float(forecast_counts.mean())
    ratio = (forecast_mean / trailing_mean) if trailing_mean > 0 else (1.0 if forecast_mean == 0 else 2.0)

    if ratio >= RISE_THRESHOLD:
        tier = "critical"
    elif ratio >= WATCH_THRESHOLD:
        tier = "watch"
    else:
        tier = "normal"

    inference_ms = round((time.perf_counter() - t0) * 1000, 1)

    result = {
        "status": "OK",
        "district": district,
        "observed": [
            {"date": d.strftime("%Y-%m-%d"), "admissions": float(a)}
            for d, a in zip(window["date"], window["admissions"])
        ],
        "forecast": [
            {"date": d, "admissions": round(float(c), 1)}
            for d, c in zip(forecast_dates, forecast_counts)
        ],
        "rise_flag": tier == "critical",
        "tier": tier,
        "trailing_mean": round(trailing_mean, 1),
        "forecast_mean": round(forecast_mean, 1),
        "last_date": last_date.strftime("%Y-%m-%d"),
        "telemetry": {
            "model_version": APP_VERSION,
            "env": ENV_BADGE,
            "inference_ms": inference_ms,
            "input_window": INPUT_WINDOW,
            "output_horizon": OUTPUT_HORIZON,
            "status": _load_status["state"],
        },
    }
    return result, None


@app.route("/")
def index():
    return render_template(
        "index.html",
        districts=DISTRICTS,
        app_version=APP_VERSION,
        env_badge=ENV_BADGE,
        input_window=INPUT_WINDOW,
        output_horizon=OUTPUT_HORIZON,
        load_status=_load_status,
    )


@app.route("/api/districts")
def api_districts():
    return jsonify({"districts": DISTRICTS})


@app.route("/api/forecast")
def api_forecast():
    if MODEL is None:
        return jsonify({"status": "ERR", "detail": f"model not loaded: {_load_status['detail']}"}), 500
    district = request.args.get("district")
    as_of = request.args.get("date")
    result, err = run_forecast(district, as_of)
    if err:
        return jsonify(err), (400 if err["status"] in ("ERR", "WARN") else 200)
    return jsonify(result)


@app.route("/api/overview")
def api_overview():
    """One call for the whole dashboard: every district's current tier +
    forecast/trailing means, for the map dots and the sortable list."""
    if MODEL is None:
        return jsonify({"status": "ERR", "detail": f"model not loaded: {_load_status['detail']}"}), 500

    as_of = request.args.get("date")
    rows = []
    counts = {"critical": 0, "watch": 0, "normal": 0, "no_data": 0}

    for i, district in enumerate(DISTRICTS):
        result, err = run_forecast(district, as_of)
        if err:
            counts["no_data"] += 1
            rows.append({
                "id": f"{i+1:04d}", "district": district, "tier": "no_data",
                "forecast_mean": None, "trailing_mean": None, "detail": err["detail"],
            })
            continue
        counts[result["tier"]] += 1
        rows.append({
            "id": f"{i+1:04d}", "district": district, "tier": result["tier"],
            "forecast_mean": result["forecast_mean"], "trailing_mean": result["trailing_mean"],
        })

    return jsonify({"status": "OK", "districts": rows, "counts": counts})


@app.route("/api/model-info")
def api_model_info():
    metrics_path = os.path.join(MODELS_DIR, "metrics.json")
    try:
        with open(metrics_path, encoding="utf-8") as f:
            metrics = json.load(f)
    except FileNotFoundError:
        return jsonify({
            "status": "WARN",
            "detail": "training metrics are not recorded yet; run write_metrics.py to add the saved terminal metrics.",
            "best_config": globals().get("CONFIG", {}),
            "input_window": INPUT_WINDOW,
            "output_horizon": OUTPUT_HORIZON,
        })
    except (OSError, json.JSONDecodeError) as e:
        return jsonify({"status": "ERR", "detail": f"could not read model metrics: {e}"}), 500

    if not isinstance(metrics, dict):
        return jsonify({"status": "ERR", "detail": "model metrics file must contain a JSON object."}), 500
    return jsonify({**metrics, "status": "OK"})


@app.route("/api/loss-curve")
def api_loss_curve():
    loss_curve_path = os.path.join(MODELS_DIR, "loss_curve.png")
    if not os.path.isfile(loss_curve_path):
        return jsonify({
            "status": "ERR",
            "detail": "loss curve image not found at models/loss_curve.png.",
        }), 404
    return send_from_directory(MODELS_DIR, "loss_curve.png", mimetype="image/png")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
