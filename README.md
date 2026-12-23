<div align="center">

# 🦟 Dengue Admissions Forecaster

### AI-powered, district-level dengue hospital admissions forecasting for Bangladesh

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-GRU%20%2F%20LSTM-EE4C2C?logo=pytorch&logoColor=white)
![Optuna](https://img.shields.io/badge/Optuna-Hyperparameter%20Tuning-3B82F6)
![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2?logo=mlflow&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?logo=flask&logoColor=white)
![License: Data CC BY 4.0](https://img.shields.io/badge/Data-CC%20BY%204.0-lightgrey)

</div>

---

## 📌 Table of Contents

1. [Overview](#-overview)
2. [Key Features](#-key-features)
3. [Scope and Limitations](#-scope-and-limitations)
4. [Tech Stack](#-tech-stack)
5. [Dataset](#-dataset)
6. [How It Works (ML Pipeline)](#-how-it-works-ml-pipeline)
7. [Model Evaluation](#-model-evaluation)
8. [Experiment Tracking with MLflow](#-experiment-tracking-with-mlflow)
9. [Model Artifacts](#-model-artifacts)
10. [Project Structure](#-project-structure)
11. [Getting Started](#-getting-started)
12. [Run the Training Pipeline](#-run-the-training-pipeline)
13. [Run the Web App](#-run-the-web-app)
14. [Web App Reference (Routes and Risk Levels)](#-web-app-reference)
15. [Deployment](#-deployment)
16. [Retraining Workflow](#-retraining-workflow)
17. [Design Decisions](#-design-decisions)
18. [Future Improvements](#-future-improvements)
19. [Troubleshooting](#-troubleshooting)
20. [Disclaimer](#-disclaimer)
21. [Data License and Citation](#-data-license-and-citation)
22. [Acknowledgements](#-acknowledgements)

---

## 🔎 Overview

**Dengue Admissions Forecaster** predicts the next **7 days** of dengue hospital admissions for each district in Bangladesh, using the previous **21 days** of admissions and weather history.

The project is a complete, end-to-end machine learning system:

- a data inspection and preparation pipeline,
- time-series feature engineering and sliding-window generation,
- PyTorch recurrent models (**GRU / LSTM**) tuned with **Optuna**,
- full experiment tracking with **MLflow**,
- and an interactive **Flask** dashboard (HTML, Tailwind CSS, Chart.js) that serves forecasts using pre-trained artifacts, so **no retraining happens at runtime**.

The goal is to support proactive public health planning by showing district-level forecasts and highlighting districts where admissions may be rising.

---

## ✨ Key Features

- 📍 **District-level forecasting** for 65 regions (64 districts plus Dhaka City).
- 🌦️ **Admissions + ERA5 weather integration** as model inputs.
- 🧠 **Recurrent deep learning** (GRU / LSTM) for sequence forecasting.
- 🎯 **Automated hyperparameter search** with Optuna.
- 📊 **Honest evaluation**: MAE and RMSE on a held-out chronological test set, compared against a *repeat-last-day* baseline.
- 📉 **Training / validation loss curves**.
- 🧪 **MLflow tracking** of every Optuna trial and the final run.
- 🔁 **Reload straight from MLflow** (`load_from_mlflow.py`) for reproducible demos and viva.
- 🖥️ **Interactive dashboard** with district forecasts and risk indicators.
- ⚡ **CPU-only inference**, no GPU needed to run the app.
- 🚀 **Deployment configs** for Render, PythonAnywhere and Databricks Apps.

---

## ⚠️ Scope and Limitations

- This is **not** total-infection estimation. It forecasts **hospital admissions** only.
- This is **not** clinical decision support.
- Forecast horizon is fixed at **7 days**.
- Risk labels are application-defined indicators, **not** validated clinical outbreak classifications.
- Performance can vary by district and season. See [Future Improvements](#-future-improvements).

---

## 🧰 Tech Stack

| Component | Technology |
|---|---|
| Language | Python |
| Deep Learning | PyTorch (GRU / LSTM) |
| Hyperparameter Optimization | Optuna |
| Experiment Tracking | MLflow |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib (loss curves), Chart.js (dashboard) |
| Web Framework | Flask + Jinja2 |
| Frontend | HTML, Tailwind CSS, JavaScript |
| Application Server | Gunicorn |
| Model Serialization | PyTorch checkpoint (`.pt`) |
| Evaluation Metrics | MAE, RMSE |
| Deployment Targets | Render, PythonAnywhere, Databricks Apps |
| Version Control | Git and GitHub |

---

## 🗂️ Dataset

**Daily District-Level Dengue Hospitalisations, Deaths and ERA5 Weather in Bangladesh, 2022–2026**
Saha, Durjoy and Sahajee Prachi, Protiti (2026). Mendeley Data, doi: [10.17632/xmkrm5mpjt.1](https://doi.org/10.17632/xmkrm5mpjt.1). Licensed **CC BY 4.0**. ERA5 weather is accessed via Open-Meteo.

The source data includes district-level dengue admissions, division-level and national-level statistics, district-level weather, district coordinates, and data provenance / quality-control information.

| Item | Location |
|---|---|
| Raw file (you download it) | `data/raw/dengue_weather_district_daily.csv` |
| Prepared file (generated) | `data/processed/daily.csv` |

`data/processed/daily.csv` is used by both the training pipeline and the Flask app.

---

## 🔬 How It Works (ML Pipeline)

```
Raw CSV ─► inspect_data.py ─► prepare.py ─► daily.csv
                                               │
                         common.py: engineer_features()
                                               │
                  Sliding windows (INPUT_WINDOW → OUTPUT_HORIZON)
                                               │
                     Chronological train / val / test split
                                               │
                   StandardScalerNP (fit on train only)
                                               │
              tune.py (Optuna, logged to MLflow) ─► best config
                                               │
          train_final.py (BEST_CONFIG) ─► models/ + MLflow run
                                               │
                         app.py (Flask) ─► Dashboard
```

**Stage 1: Data preparation.** `inspect_data.py` reports columns and date ranges; `prepare.py` builds a clean, chronological per-district daily dataset.

**Stage 2: Feature engineering.** `engineer_features()` in `common.py` builds temporal and weather features. The **same function is reused at inference time** so training and prediction stay consistent.

**Stage 3: Window generation.** Observations become input sequences and targets using `INPUT_WINDOW` (21 days of history) and `OUTPUT_HORIZON` (7 days ahead).

**Stage 4: Chronological split and scaling.** Sequences are split into train, validation and held-out test sets **in time order**, so future data never leaks into earlier training. A custom `StandardScalerNP` is fitted on training data only, then applied to validation and test. Its parameters are saved for inference.

**Stage 5: Hyperparameter optimization.** Optuna explores recurrent cell type (GRU / LSTM), hidden size, number of layers, dropout, learning rate and batch size. Every trial is logged to MLflow.

**Stage 6: Final training.** `train_final.py` retrains the best configuration (`BEST_CONFIG`) with early stopping, tracks best validation loss, saves the checkpoint and artifacts, and logs everything to MLflow.

---

## 📏 Model Evaluation

The final model is evaluated on a **held-out chronological test set**.

| Metric | Meaning |
|---|---|
| **MAE** | Average absolute difference between actual and predicted admissions |
| **RMSE** | Like MAE, but penalizes large errors more heavily |

The model is compared against a **repeat-last-day baseline** (predict that future days equal the last observed day). The evaluation reports:

- Model test MAE and RMSE
- Baseline MAE and RMSE

A model that cannot beat this simple baseline is not adding value, so this comparison is the main sanity check. Results are logged to MLflow and saved to `models/metrics.json` for the dashboard's About panel.

---

## 🧪 Experiment Tracking with MLflow

Experiment name: **`dengue-admissions-forecaster`**

MLflow records:

- Model hyperparameters and Optuna trial results
- Number of input features, input window and forecast horizon
- Best validation loss
- Test MAE / RMSE and baseline metrics
- Training loss curve
- Model artifacts

```bash
mlflow ui          # open http://127.0.0.1:5000
```

> The Flask dashboard does **not** need an MLflow server. It loads the exported checkpoint directly.
> Note: `mlflow ui` and the Flask app both default to port 5000. Run one on a different port (for example `mlflow ui --port 5001`) if you use them together.

`mlruns/` holds local MLflow data and is excluded from Git.

---

## 📦 Model Artifacts

Created in `models/` after final training:

| File | Purpose |
|---|---|
| `model.pt` | Trained PyTorch checkpoint |
| `scaler_mean.npy` | Saved feature means |
| `scaler_std.npy` | Saved feature standard deviations |
| `feature_cols.json` | Ordered model feature columns |
| `loss_curve.png` | Training vs validation loss plot |
| `metrics.json` | Saved evaluation metrics (powers the About panel) |

These let the Flask app run without the training environment. Forecasts work even if `metrics.json` is missing.

---

## 🧱 Project Structure

```text
dengue-forecaster/
├── app.py                         # Flask API + inference routes
├── app.yaml                       # Databricks Apps config
├── render.yaml                    # Render config
├── wsgi.py                        # WSGI entry point
├── common.py                      # Constants, features, windowing, model, training, baseline, metrics
├── inspect_data.py                # Raw data inspection
├── prepare.py                     # Builds data/processed/daily.csv
├── tune.py                        # Optuna search (logged to MLflow)
├── train_final.py                 # Final training with BEST_CONFIG
├── write_metrics.py               # Records metrics from saved checkpoint, no retraining
├── load_from_mlflow.py            # Reload model from MLflow and predict
├── requirements.txt
├── requirements-pythonanywhere.txt  # CPU-only PyTorch runtime deps
├── data/
│   ├── raw/                       # place dengue_weather_district_daily.csv here
│   └── processed/daily.csv
├── models/
│   ├── model.pt
│   ├── scaler_mean.npy
│   ├── scaler_std.npy
│   ├── feature_cols.json
│   ├── metrics.json
│   └── loss_curve.png
├── templates/index.html           # Dashboard UI
├── static/                        # CSS / JS assets
├── mlruns/                        # local MLflow data (git-ignored)
├── README.md
└── .gitignore
```

| Script | Purpose |
|---|---|
| `inspect_data.py` | Reports raw columns and date ranges |
| `prepare.py` | Builds the per-district daily dataset |
| `common.py` | Core library: constants, splitting, `Dataset`, model, training loop, baseline, metrics |
| `tune.py` | Optuna hyperparameter search, every trial in MLflow |
| `train_final.py` | Retrains best config, logs test metrics and model |
| `write_metrics.py` | Writes metrics from an existing checkpoint without retraining |
| `load_from_mlflow.py` | Reload-and-predict from MLflow (great for demos and viva) |
| `app.py` | Flask API and inference routes |

---

## 🚀 Getting Started

### Prerequisites

- Python (3.13 recommended; matches the PythonAnywhere target)
- Git
- VS Code or any Python IDE

### 1. Clone the repository

```bash
git clone https://github.com/minaheljaved007/Dengue-Health-forcaster.git
cd Dengue-Health-forcaster
```

### 2. Create and activate a virtual environment

**Windows (PowerShell)**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Get the data (only needed if you will retrain)

Download the dataset from [Mendeley Data](https://doi.org/10.17632/xmkrm5mpjt.1) and place `dengue_weather_district_daily.csv` in `data/raw/`.

### 5. Check the runtime files exist (needed to run the app)

```text
data/processed/daily.csv
models/model.pt
models/scaler_mean.npy
models/scaler_std.npy
models/feature_cols.json
```

If these are present, you can jump straight to [Run the Web App](#-run-the-web-app).

---

## 🏋️ Run the Training Pipeline

Run in order:

```bash
# 1. Inspect the raw file, then edit constants in common.py to match:
#    DATE_COL / DISTRICT_COL / ADMISSIONS_COL / WEATHER_COLS / EXCLUDE_COLS
python inspect_data.py

# 2. Build the processed dataset -> data/processed/daily.csv
python prepare.py

# 3. Hyperparameter search. Smoke test first and time it.
python tune.py --n-trials 5
#    Then the full search:
python tune.py --n-trials 20

# 4. Inspect trials in MLflow
mlflow ui

# 5. Paste the best trial's params into BEST_CONFIG in train_final.py

# 6. Final training -> models/ + MLflow run
python train_final.py

# 7. (Viva) reload the model straight from MLflow and predict
python load_from_mlflow.py --district Dhaka
```

Optional: `python write_metrics.py` records metrics from the saved checkpoint without retraining.

---

## 🖥️ Run the Web App

```bash
python app.py
```

Open **http://127.0.0.1:5000**.

Or with Gunicorn (Linux / macOS / WSL):

```bash
gunicorn --bind 0.0.0.0:5000 --workers 2 --timeout 60 wsgi:app
```

At startup the app loads the model checkpoint, config, feature columns, scaler parameters and the processed dataset, all on **CPU**.

---

## 🧭 Web App Reference

### Routes

| Route | Description |
|---|---|
| `/` | Main forecasting dashboard |
| `/api/districts` | Available districts |
| `/api/overview` | District summaries and risk information |
| `/api/forecast` | 7-day forecast for a selected district |
| `/api/loss-curve` | Saved training / validation loss curve |

### Risk indicators

Defined in `app.py`, relative to the trailing 7-day mean:

| Level | Rule |
|---|---|
| 🔴 **Critical** | Forecast is greater than **1.10×** the trailing 7-day mean |
| 🟠 **Watch** | At or above the trailing 7-day mean, but not above the critical threshold |

These are application-defined indicators, **not** independently validated clinical classifications.

---

## ☁️ Deployment

Deployment is optional. You do not need it to run or grade the project locally. Only inference artifacts are needed in production, never the training data or MLflow.

### Option A: Render

`render.yaml` configures a native Python service:

- Build: `pip install -r requirements.txt`
- Start: `gunicorn --bind 0.0.0.0:$PORT --workers 2 --timeout 60 wsgi:app`

Connect the GitHub repo to Render and deploy.

### Option B: PythonAnywhere (manual WSGI)

Use the Python version that matches your account's system image (Python 3.13 for the `innit` image). Do not copy your local virtualenv.

1. Upload or clone the project. Keep these runtime assets: `data/processed/daily.csv`, `models/model.pt`, `models/feature_cols.json`, `models/scaler_mean.npy`, `models/scaler_std.npy`. (`models/loss_curve.png` and `models/metrics.json` power the About panel only.)
2. In a Bash console, create a virtualenv and install inference-only dependencies:
   ```bash
   mkvirtualenv --python=/usr/bin/python3.13 dengue-forecaster
   workon dengue-forecaster
   pip install -r requirements-pythonanywhere.txt
   ```
3. Create a **Manual configuration** web app (Python 3.13) and set the Virtualenv to `/home/<username>/.virtualenvs/dengue-forecaster`.
4. Edit the WSGI configuration file:
   ```python
   import sys
   project_home = "/home/<username>/dengue-forecaster"
   if project_home not in sys.path:
       sys.path.insert(0, project_home)
   from wsgi import application
   ```
5. Reload the web app. Flask serves its own `static/` files, and you must **not** call `app.run()` in the WSGI file.

`requirements-pythonanywhere.txt` uses **CPU-only PyTorch**. Verify that your account can reach the PyTorch CPU wheel index and has enough disk and memory before deploying.

### Option C: Databricks Apps *(in progress)*

`app.yaml` starts the Flask app through Gunicorn on the port Databricks provides:

```yaml
command:
  - gunicorn
  - app:app
  - --bind
  - 0.0.0.0:$DATABRICKS_APP_PORT
  - -w
  - "2"
  - --timeout
  - "60"
```

Requirements: a synced GitHub repo, correct app config, a valid start command, compatible dependencies, and accessible model artifacts and processed data.

> **Status:** the first deployment hit a configuration issue that is being investigated (repo sync, startup command, dependencies, entry point). A successful live deployment has not yet been confirmed.

---

## 🔄 Retraining Workflow

Training and inference are fully separate. The deployed app never retrains.

1. Inspect and prepare the dataset.
2. Run `tune.py`.
3. Review the best trial in MLflow.
4. Update `BEST_CONFIG` in `train_final.py`.
5. Run `python train_final.py`.
6. Review test MAE and RMSE.
7. Compare against the baseline.
8. Verify the files in `models/`.
9. Test the Flask app with the new artifacts.
10. Commit the updated artifacts for deployment.

---

## 🧠 Design Decisions

- **Training / inference separation:** the dashboard opens instantly and never retrains.
- **CPU inference:** no GPU infrastructure needed.
- **Saved artifacts:** model, scaler and feature list are exported separately, so the app deploys without the training environment.
- **Chronological splits:** respects time order and prevents leakage.
- **Baseline comparison:** judged against repeat-last-day, not just training loss.
- **Shared feature engineering:** the same `engineer_features()` is used in training and inference.

---

## 🔭 Future Improvements

- Broader evaluation across districts and seasons, plus more thorough backtesting
- Additional weather and environmental predictors
- Better handling of missing observations
- Model calibration and uncertainty estimation
- Automated model versioning and performance monitoring
- Validation of district-level risk thresholds
- Production deployment and reliability testing

---

## 🛠️ Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError` for model or scaler files | Run `train_final.py`, or make sure everything in `models/` is committed and present |
| Column name errors in `prepare.py` | Re-run `inspect_data.py` and update the column constants in `common.py` |
| Port 5000 already in use | Stop `mlflow ui`, or run it with `--port 5001` |
| PyTorch install fails on PythonAnywhere | Use `requirements-pythonanywhere.txt` (CPU-only) and check disk quota |
| Databricks app does not start | Check `app.yaml` command, entry point `app:app`, dependencies and artifact paths |
| `mlruns/` missing after clone | Expected. It is git-ignored. Re-run tuning / training to recreate it |

---

## 📜 Disclaimer

Dengue Admissions Forecaster is an **academic machine learning and decision-support project**. Forecasts and risk indicators support exploratory analysis and public health planning only. They are **not** confirmed diagnoses, official outbreak declarations, or a replacement for public health authorities and epidemiological assessment.

---

## 📚 Data License and Citation

Dataset: Saha, Durjoy, & Sahajee Prachi, Protiti (2026). *Daily District-Level Dengue Hospitalisations, Deaths and ERA5 Weather in Bangladesh, 2022–2026*. Mendeley Data. doi:[10.17632/xmkrm5mpjt.1](https://doi.org/10.17632/xmkrm5mpjt.1) (CC BY 4.0). ERA5 weather accessed via Open-Meteo. The project covers 64 districts plus Dhaka City (65 regions).

---

## 🙏 Acknowledgements

Developed as an academic project applying AI, deep learning, time-series forecasting and web technologies to a public health challenge.

**Repository:** https://github.com/minaheljaved007/Dengue-Health-forcaster
