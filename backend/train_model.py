"""
MadhuJay — glucose forecasting + risk-classification training pipeline.

Trains on the UVA/Padova T1DMS simulator traces (adult_*.csv, adolescent_*.csv).
Two real models come out of this:

  1. forecast_model.pkl   — regressor predicting CGM 30 minutes ahead
                            (10 steps, since the simulator samples every 3 min)
  2. risk_model.pkl       — classifier predicting {in-range, hypo, hyper} for
                            that same future point, using the same features

This is intentionally simple (gradient boosting on lag + rate-of-change
features) — it is NOT a replacement for the UVA/Padova physiological
simulator itself, and it is NOT a clinical dosing model. Treat its output
as a decision-support signal (e.g. "trending toward hypo in ~30 min, alert
the patient") layered on top of the real-time CGM feed, not as something
that drives insulin dosing on its own.
"""
import glob
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, accuracy_score, f1_score

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODEL_DIR = Path(__file__).resolve().parent / "model"
MODEL_DIR.mkdir(exist_ok=True)

HORIZON_STEPS = 10          # 10 * 3min = 30 min ahead
N_LAGS = 5                  # use the last 5 readings (15 min of history) as features
HYPO_THRESH = 70
HYPER_THRESH = 180


def load_all_traces() -> pd.DataFrame:
    frames = []
    for f in sorted(glob.glob(str(DATA_DIR / "ad*_*.csv"))):
        df = pd.read_csv(f)
        df["Time"] = pd.to_datetime(df["Time"])
        df["patient"] = Path(f).stem
        df = df.sort_values("Time").reset_index(drop=True)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-patient lag features + rate of change + meal/insulin context."""
    out = []
    for pid, g in df.groupby("patient"):
        g = g.sort_values("Time").reset_index(drop=True)
        for lag in range(1, N_LAGS + 1):
            g[f"cgm_lag{lag}"] = g["CGM"].shift(lag)
        g["roc"] = g["CGM"].diff()                       # rate of change, mg/dL per 3min
        g["roc_avg3"] = g["roc"].rolling(3).mean()
        g["cho_recent"] = g["CHO"].rolling(5, min_periods=1).sum()   # carbs in last 15 min
        g["insulin_recent"] = g["insulin"].rolling(10, min_periods=1).sum()  # last 30 min
        g["target_cgm"] = g["CGM"].shift(-HORIZON_STEPS)
        g["target_class"] = np.where(
            g["target_cgm"] < HYPO_THRESH, "hypo",
            np.where(g["target_cgm"] > HYPER_THRESH, "hyper", "in_range")
        )
        out.append(g)
    full = pd.concat(out, ignore_index=True)
    feature_cols = [f"cgm_lag{i}" for i in range(1, N_LAGS + 1)] + [
        "CGM", "roc", "roc_avg3", "cho_recent", "insulin_recent"
    ]
    full = full.dropna(subset=feature_cols + ["target_cgm"])
    return full, feature_cols


def train():
    raw = load_all_traces()
    full, feature_cols = engineer_features(raw)

    # split by patient (group split) so we validate on patients unseen during training —
    # this is the honest way to report accuracy for a per-patient time series like this
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    train_idx, test_idx = next(splitter.split(full, groups=full["patient"]))
    train_df, test_df = full.iloc[train_idx], full.iloc[test_idx]

    X_train, y_train = train_df[feature_cols], train_df["target_cgm"]
    X_test, y_test = test_df[feature_cols], test_df["target_cgm"]

    reg = GradientBoostingRegressor(random_state=42, n_estimators=200, max_depth=3, learning_rate=0.05)
    reg.fit(X_train, y_train)
    pred = reg.predict(X_test)
    mae = mean_absolute_error(y_test, pred)

    clf = GradientBoostingClassifier(random_state=42, n_estimators=200, max_depth=3, learning_rate=0.05)
    clf.fit(X_train, train_df["target_class"])
    pred_class = clf.predict(X_test)
    acc = accuracy_score(test_df["target_class"], pred_class)
    f1 = f1_score(test_df["target_class"], pred_class, average="macro")

    with open(MODEL_DIR / "forecast_model.pkl", "wb") as f:
        pickle.dump({"model": reg, "features": feature_cols, "horizon_min": 30}, f)
    with open(MODEL_DIR / "risk_model.pkl", "wb") as f:
        pickle.dump({"model": clf, "features": feature_cols, "horizon_min": 30}, f)

    metrics = {
        "n_patients_total": int(full["patient"].nunique()),
        "n_patients_train": int(train_df["patient"].nunique()),
        "n_patients_test": int(test_df["patient"].nunique()),
        "test_patients": sorted(test_df["patient"].unique().tolist()),
        "forecast_mae_mgdl": round(float(mae), 2),
        "risk_class_accuracy": round(float(acc), 4),
        "risk_class_macro_f1": round(float(f1), 4),
        "horizon_minutes": 30,
        "n_lags_used": N_LAGS,
    }
    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    train()
