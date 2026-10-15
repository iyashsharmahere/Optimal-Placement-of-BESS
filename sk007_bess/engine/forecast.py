"""Demand forecasting: histogram gradient boosting vs a persistence baseline.
Chronological split only - future data never leaks into training (spec section 8).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .data import dataset_fingerprint


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.reset_index(drop=True)
    out = pd.DataFrame(index=d.index)
    out["timestamp"] = d["timestamp"]
    for lag in (24, 48, 168):
        out[f"demand_lag{lag}"] = d["demand_kw"].shift(lag)
    out["hour"] = d["timestamp"].dt.hour
    out["dow"] = d["timestamp"].dt.dayofweek
    out["month"] = d["timestamp"].dt.month
    out["doy"] = d["timestamp"].dt.dayofyear
    out["temperature_c"] = d["temperature_c"] if "temperature_c" in d.columns else np.nan
    out["target"] = d["demand_kw"]
    return out.dropna(subset=["demand_lag24", "demand_lag48", "demand_lag168"])


def fit_and_compare(df: pd.DataFrame, test_fraction=0.2, seed=0):
    feat = build_features(df)
    if len(feat) < 24 * 30:
        return {"ok": False, "reason": f"Need at least 30 days of hourly data; got {len(feat)} usable rows."}
    k = int(len(feat) * (1 - test_fraction))
    train, test = feat.iloc[:k], feat.iloc[k:]          # chronological, never shuffled
    xcols = [c for c in feat.columns if c not in ("target", "timestamp")]
    model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, random_state=seed)
    model.fit(train[xcols], train["target"])
    pred = model.predict(test[xcols])
    y = test["target"].to_numpy()
    pers = test["demand_lag24"].to_numpy()              # persistence: t = t - 24h

    def mae(a, b): return float(np.mean(np.abs(a - b)))
    def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))

    fp = dataset_fingerprint(df)
    return {"ok": True, "model": model, "feature_columns": xcols,
            "model_mae_kw": mae(y, pred), "model_rmse_kw": rmse(y, pred),
            "persistence_mae_kw": mae(y, pers), "persistence_rmse_kw": rmse(y, pers),
            "train_rows": int(k), "test_rows": int(len(test)),
            "test_start": str(test["timestamp"].iloc[0]),
            "test_end": str(test["timestamp"].iloc[-1]),
            "test_timestamps": test["timestamp"].to_numpy(),
            "y_true": y, "y_pred": pred,
            "data_fingerprint": fp,
            "model_version": f"hgb200_{k}rows_{fp[:8]}"}


def forecast_next_hours(df: pd.DataFrame, model, feature_columns, hours=24):
    ts = pd.DatetimeIndex(df["timestamp"])
    hist = df["demand_kw"].to_numpy(dtype=float)
    if len(hist) < 168:
        raise ValueError("Need at least 7 days of history for the lag features.")
    fut = pd.date_range(ts[-1] + pd.Timedelta(hours=1), periods=hours, freq="h")
    rows = []
    for i, t in enumerate(fut):
        def lag(h):
            j = len(hist) + i - h
            return float(hist[j]) if j >= 0 else np.nan
        rows.append({"demand_lag24": lag(24), "demand_lag48": lag(48),
                     "demand_lag168": lag(168), "hour": t.hour, "dow": t.dayofweek,
                     "month": t.month, "doy": t.dayofyear, "temperature_c": np.nan})
    X = pd.DataFrame(rows)[feature_columns]
    return pd.DataFrame({"timestamp": fut, "demand_kw_forecast": model.predict(X)})
