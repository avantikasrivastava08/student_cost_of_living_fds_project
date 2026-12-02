"""Shared paths and helpers for the CampusPulse pipeline."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parent
OUT = FOLDER / "outputs"
DATA = OUT / "data"
FIG = OUT / "figures"
RES = OUT / "results"
MODELS = OUT / "models"

CLEANED_FILE = FOLDER / "cleaned_dataset.csv"        # produced by data_cleaning_simple.py
ANALYSIS_FILE = DATA / "analysis_dataset.csv"        # produced by step2
ML_READY_FILE = DATA / "ml_ready_dataset.csv"        # produced by step2

ALPHA = 0.05
SEED = 42


def ensure_dirs():
    for d in (DATA, FIG, RES, MODELS):
        d.mkdir(parents=True, exist_ok=True)


def save_json(obj, name):
    ensure_dirs()
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def load_json(name):
    with open(RES / name, encoding="utf-8") as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    return str(o)


def load_analysis():
    """Load the analysis dataset with correct dtypes."""
    df = pd.read_csv(ANALYSIS_FILE)
    for c in ("expenditure_outlier", "overspender", "allowance_zero"):
        if c in df.columns:
            df[c] = df[c].astype(bool)
    return df


def modelling_rows(df):
    """Rows usable for expenditure modelling / most statistics:
    expenditure known and not an extreme outlier."""
    return df[df["expenditure"].notna() & ~df["expenditure_outlier"]].copy()
