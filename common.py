"""
common.py  —  FR-3 to FR-7

Shared constants, windowing/split logic, the PyTorch Dataset/model, the
training loop, the baseline, and metrics. Both tune.py and train_final.py
import from here so there's exactly one definition of "how windows are
built" and "what the model looks like".

>>> SET THESE AFTER RUNNING inspect_data.py <<<
"""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset

# --------------------------------------------------------------------------
# 1. COLUMN NAMES — confirm these against inspect_data.py's output before
#    running prepare.py. These are placeholders matching the dataset's
#    documented field names; adjust if your downloaded copy differs.
# --------------------------------------------------------------------------
DATE_COL = "date"
DISTRICT_COL = "region"
ADMISSIONS_COL = "new_total_24h"
WEATHER_COLS = [
    "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
    "relative_humidity_2m_mean", "precipitation_sum", "precipitation_hours",
    "wind_speed_10m_max",
]
EXCLUDE_COLS = []

INPUT_WINDOW = 21
OUTPUT_HORIZON = 7

# --------------------------------------------------------------------------
# 2. WINDOWING  (FR-3) — windows never cross a district or a data-gap boundary
# --------------------------------------------------------------------------

def split_into_segments(district_df: pd.DataFrame) -> list[pd.DataFrame]:
    """A 'segment' is a run of consecutive calendar days with no missing
    admissions value. Splitting here is what stops a window from crossing
    a gap the interpolation step didn't fill."""
    district_df = district_df.sort_values("date").reset_index(drop=True)
    is_valid = district_df["admissions"].notna()
    # group consecutive True/False runs
    group_id = (is_valid != is_valid.shift()).cumsum()
    segments = []
    for _, g in district_df.groupby(group_id):
        if is_valid.loc[g.index[0]]:
            segments.append(g.reset_index(drop=True))
    return segments


def make_windows(daily_df: pd.DataFrame, feature_cols: list[str]):
    """Returns X (n, INPUT_WINDOW, n_features), y (n, OUTPUT_HORIZON),
    and a parallel list of (district, window_start_date) for traceability."""
    xs, ys, meta = [], [], []
    for district, d_df in daily_df.groupby("district"):
        for seg in split_into_segments(d_df):
            arr = seg[feature_cols].values.astype(np.float32)
            dates = seg["date"].values
            n = len(seg)
            total = INPUT_WINDOW + OUTPUT_HORIZON
            for start in range(0, n - total + 1):
                x = arr[start:start + INPUT_WINDOW]
                y = seg["admissions"].values[start + INPUT_WINDOW:start + total].astype(np.float32)
                xs.append(x)
                ys.append(y)
                meta.append((district, dates[start]))
    if not xs:
        raise ValueError("No windows could be built — check that segments are >= "
                          f"{INPUT_WINDOW + OUTPUT_HORIZON} days long.")
    return np.stack(xs), np.stack(ys), meta


# --------------------------------------------------------------------------
# 3. FEATURE ENGINEERING — log-scaled admissions, weather, day-of-year
#    sin/cos, district one-hot (FR-5/6, Sec. 4)
# --------------------------------------------------------------------------

def engineer_features(daily_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = daily_df.copy()
    df["log_admissions"] = np.log1p(df["admissions"])
    doy = pd.to_datetime(df["date"]).dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    district_dummies = pd.get_dummies(df["district"], prefix="dist", dtype=np.float32)
    df = pd.concat([df, district_dummies], axis=1)

    feature_cols = (["log_admissions"] + WEATHER_COLS + ["doy_sin", "doy_cos"]
                     + list(district_dummies.columns))
    return df, feature_cols


# --------------------------------------------------------------------------
# 4. CHRONOLOGICAL SPLIT + SCALING  (FR-4) — scalers fit on TRAIN ONLY
# --------------------------------------------------------------------------

class StandardScalerNP:
    """Minimal per-channel standard scaler (mean/std over axis 0,1) so we
    don't need an extra dependency for a 3D (n, time, channels) array."""
    def fit(self, X: np.ndarray):
        self.mean_ = X.mean(axis=(0, 1), keepdims=True)
        self.std_ = X.std(axis=(0, 1), keepdims=True) + 1e-8
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_


def chronological_split(X, y, meta, train_frac=0.7, val_frac=0.15):
    """Sorts windows by their start date, then slices sequentially so no
    future data leaks into training or validation."""
    order = np.argsort([pd.Timestamp(m[1]) for m in meta])
    X, y = X[order], y[order]
    n = len(X)
    i_train = int(n * train_frac)
    i_val = int(n * (train_frac + val_frac))
    return (X[:i_train], y[:i_train]), (X[i_train:i_val], y[i_train:i_val]), (X[i_val:], y[i_val:])


# --------------------------------------------------------------------------
# 5. DATASET / DATALOADER  (FR-5)
# --------------------------------------------------------------------------

class WindowDataset(Dataset):
    def __init__(self, X: np.ndarray, y_counts: np.ndarray):
        self.X = torch.from_numpy(X).float()
        # Model predicts log1p(counts); keep raw counts too for metrics.
        self.y_log = torch.from_numpy(np.log1p(y_counts)).float()
        self.y_counts = torch.from_numpy(y_counts).float()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y_log[idx], self.y_counts[idx]


# --------------------------------------------------------------------------
# 6. MODEL  (FR-6) — LSTM/GRU + linear head, 7 outputs
# --------------------------------------------------------------------------

class SeqForecaster(nn.Module):
    def __init__(self, n_features: int, cell_type: str = "lstm", hidden_size: int = 64,
                 num_layers: int = 1, dropout: float = 0.2, horizon: int = OUTPUT_HORIZON):
        super().__init__()
        rnn_cls = nn.LSTM if cell_type.lower() == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=n_features, hidden_size=hidden_size, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, horizon)

    def forward(self, x):
        out, _ = self.rnn(x)          # (batch, seq, hidden)
        last = out[:, -1, :]          # last timestep's hidden state
        last = self.dropout(last)
        return self.head(last)        # (batch, horizon), log-scale


# --------------------------------------------------------------------------
# 7. TRAINING LOOP  (FR-7) — zero_grad -> forward -> loss -> backward -> step;
#    validation under eval()/no_grad()
# --------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, loss_fn, device, grad_clip=1.0):
    model.train()
    total_loss = 0.0
    for x, y_log, _ in loader:
        x, y_log = x.to(device), y_log.to(device)
        optimizer.zero_grad()
        pred = model(x)
        loss = loss_fn(pred, y_log)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += loss.item() * x.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    for x, y_log, _ in loader:
        x, y_log = x.to(device), y_log.to(device)
        pred = model(x)
        loss = loss_fn(pred, y_log)
        total_loss += loss.item() * x.size(0)
    return total_loss / len(loader.dataset)


def fit(model, train_loader, val_loader, device, lr=1e-3, max_epochs=100, patience=10):
    """Full training loop with early stopping on validation loss (Sec. 4)."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.HuberLoss()  # applied on log1p(counts), per PRD Sec. 4
    best_val = float("inf")
    best_state = None
    epochs_no_improve = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(max_epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_loss = evaluate(model, val_loader, loss_fn, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, best_val


# --------------------------------------------------------------------------
# 8. BASELINE + METRICS  (Sec. 4) — repeat-last-day baseline; MAE/RMSE on
#    real counts, model vs. baseline
# --------------------------------------------------------------------------

def repeat_last_day_baseline(X_raw_log_admissions_last_step: np.ndarray, horizon: int = OUTPUT_HORIZON):
    """Baseline forecast: the last observed day's admissions, repeated
    for `horizon` days. Input is log1p(admissions); output is raw counts."""
    last_count = np.expm1(X_raw_log_admissions_last_step)
    return np.repeat(last_count[:, None], horizon, axis=1)


def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


@torch.no_grad()
def predict_counts(model, X: np.ndarray, device) -> np.ndarray:
    model.eval()
    x_t = torch.from_numpy(X).float().to(device)
    pred_log = model(x_t).cpu().numpy()
    return np.expm1(pred_log)
