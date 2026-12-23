"""
inspect_data.py  —  FR-1

Reports what's inside data/raw/ before we write any pipeline code that
assumes column names. Run this FIRST, read its output, then fill in
the COLUMN NAME constants at the top of common.py.

Usage:
    python inspect_data.py
    python inspect_data.py --path data/raw/some_file.csv
"""
import argparse
import glob
import os

import pandas as pd

RAW_DIR = "data/raw"


def find_candidate_files(path=None):
    if path:
        return [path]
    patterns = ["*.csv", "*.CSV", "**/*.csv"]
    files = []
    for p in patterns:
        files.extend(glob.glob(os.path.join(RAW_DIR, p), recursive=True))
    return sorted(set(files))


def guess_key_columns(df: pd.DataFrame) -> dict:
    """Best-effort guess at the columns we'll actually need downstream.
    This is a *hint*, not a guarantee — confirm by eye against the printout."""
    guesses = {"date": None, "district": None, "admissions": None, "weather": []}
    for col in df.columns:
        lc = col.lower()
        if guesses["date"] is None and ("date" in lc or lc == "day"):
            guesses["date"] = col
        if guesses["district"] is None and ("district" in lc or "region" in lc or "zila" in lc):
            guesses["district"] = col
        if guesses["admissions"] is None and ("admission" in lc or "case" in lc or "hospital" in lc):
            guesses["admissions"] = col
        if any(k in lc for k in ["temp", "rain", "precip", "humid", "wind", "pressure", "solar"]):
            guesses["weather"].append(col)
    return guesses


def inspect_file(path: str):
    print(f"\n{'='*70}\nFILE: {path}\n{'='*70}")
    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"size: {size_mb:.1f} MB")

    # Read only a chunk first in case the file is huge; then confirm full shape.
    head = pd.read_csv(path, nrows=5)
    print(f"\ncolumns ({len(head.columns)}):")
    for c in head.columns:
        print(f"  - {c}  (dtype sample: {head[c].dtype})")

    print("\nfirst 5 rows:")
    print(head.to_string())

    # Full pass for shape / date range / district list — dengue surveillance
    # CSVs are modest enough per-district that a full read is fine.
    df = pd.read_csv(path)
    print(f"\nfull shape: {df.shape}")

    guesses = guess_key_columns(df)
    print("\nguessed key columns (VERIFY THESE BY EYE):")
    for k, v in guesses.items():
        print(f"  {k}: {v}")

    if guesses["date"]:
        dates = pd.to_datetime(df[guesses["date"]], errors="coerce")
        print(f"\ndate range: {dates.min()} -> {dates.max()}  "
              f"({dates.isna().sum()} unparsable rows)")

    if guesses["district"]:
        districts = df[guesses["district"]].dropna().unique()
        print(f"\ndistricts found ({len(districts)}): {sorted(districts.tolist())}")

    null_counts = df.isna().sum()
    nonzero_nulls = null_counts[null_counts > 0]
    if len(nonzero_nulls):
        print("\ncolumns with missing values:")
        print(nonzero_nulls.to_string())
    else:
        print("\nno missing values detected.")

    # Flag any columns that look like the dataset's own precomputed
    # lag/rolling features — per the PRD these must be EXCLUDED so our
    # own history construction doesn't leak.
    lag_like = [c for c in df.columns if any(
        tok in c.lower() for tok in ["lag", "rolling", "_ma", "mean_7", "mean_14", "shift"]
    )]
    if lag_like:
        print(f"\n[!] possible pre-built lag/rolling columns to EXCLUDE: {lag_like}")

    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=None, help="Inspect a single file instead of scanning data/raw/")
    args = ap.parse_args()

    files = find_candidate_files(args.path)
    if not files:
        print(f"No CSV files found under {RAW_DIR}/. "
              f"Unzip the Zenodo download there first (see README.md).")
        return

    print(f"Found {len(files)} file(s) to inspect: {files}")
    for f in files:
        inspect_file(f)

    print("\nNext step: open common.py and set DATE_COL / DISTRICT_COL / "
          "ADMISSIONS_COL / WEATHER_COLS based on what you saw above, "
          "then run prepare.py.")


if __name__ == "__main__":
    main()
