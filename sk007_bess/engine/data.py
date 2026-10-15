"""Dataset ingestion, mapping, validation, typical-day extraction,
synthetic 5-year generator and fingerprinting (staleness detection)."""
import hashlib
import os
import sys

import numpy as np
import pandas as pd

CANONICAL_FIELDS = {
    "timestamp": "Timestamp (date-time)",
    "demand_kw": "Feeder active demand (kW)",
    "demand_kvar": "Feeder reactive demand (kVAr) - optional",
    "tariff_rs_per_kwh": "Energy tariff (Rs/kWh) - optional",
    "temperature_c": "Air temperature (degC) - optional",
}
REQUIRED_FIELDS = ["timestamp", "demand_kw"]


def guess_mapping(raw: pd.DataFrame) -> dict:
    cols = [str(c) for c in raw.columns]

    def find(exclude, *keys):
        for c in cols:
            cl = c.lower()
            if any(x in cl for x in exclude):
                continue
            if any(k in cl for k in keys):
                return c
        return None

    m = {
        "timestamp": find((), "timestamp", "datetime", "date"),
        "demand_kw": find(("kvar", "reactive"), "demand", "load", "active", "kw"),
        "demand_kvar": find((), "kvar", "reactive"),
        "tariff_rs_per_kwh": find((), "tariff", "price", "rate"),
        "temperature_c": find((), "temp"),
    }
    return {k: v for k, v in m.items() if v}


def apply_mapping(raw: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    rename = {src: canon for canon, src in mapping.items() if src}
    return raw.rename(columns=rename)


def validate(df: pd.DataFrame):
    """Returns (issues, cleaned_df). issues: list of (severity, message).
    cleaned_df is None if any error makes the data unusable."""
    issues = []
    for f in REQUIRED_FIELDS:
        if f not in df.columns:
            issues.append(("error", f"Required column '{f}' is missing."))
    if any(s == "error" for s, _ in issues):
        return issues, None

    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    if (n := int(ts.isna().sum())):
        issues.append(("error", f"{n} timestamp value(s) could not be parsed."))
    dkw = pd.to_numeric(df["demand_kw"], errors="coerce")
    if (n := int(dkw.isna().sum())):
        issues.append(("error", f"{n} demand_kw value(s) are not numeric."))
    if any(s == "error" for s, _ in issues):
        return issues, None

    out = pd.DataFrame({"timestamp": ts, "demand_kw": dkw.astype(float)})
    for opt in ("demand_kvar", "tariff_rs_per_kwh", "temperature_c"):
        if opt in df.columns:
            v = pd.to_numeric(df[opt], errors="coerce")
            if (n := int(v.isna().sum())):
                issues.append(("warning", f"{n} non-numeric value(s) in optional column '{opt}' became NaN."))
            out[opt] = v.astype(float)

    out = out.sort_values("timestamp").reset_index(drop=True)
    if (n := int(out["timestamp"].duplicated().sum())):
        issues.append(("error", f"{n} duplicate timestamp(s) found."))
    if any(s == "error" for s, _ in issues):
        return issues, None

    if (n := int((out["demand_kw"] <= 0).sum())):
        issues.append(("warning", f"{n} non-positive demand value(s) - check the data."))
    mx = float(out["demand_kw"].max())
    if mx > 1e5:
        issues.append(("warning", f"Peak demand {mx:,.0f} kW is above 100 MW - units may be watts, not kW."))
    if mx < 100:
        issues.append(("warning", f"Peak demand {mx:,.0f} kW is very small for a distribution feeder - check units."))

    freq = pd.infer_freq(pd.DatetimeIndex(out["timestamp"])) if len(out) >= 3 else None
    if freq is None and len(out) >= 3:
        issues.append(("warning", "Timestamps are not evenly spaced - resample before hour-based analysis."))
    issues.append(("info", f"{len(out):,} records from {out['timestamp'].iloc[0]} to "
                           f"{out['timestamp'].iloc[-1]} (interval: {freq or 'irregular'})."))
    return issues, out


def typical_day(df: pd.DataFrame, mode: str = "mean", start=None, end=None) -> pd.DataFrame:
    """24-hour profile. mode='mean' -> average by hour; mode='peak' -> the highest-peak day."""
    d = df
    if start is not None:
        d = d[d["timestamp"] >= pd.Timestamp(start)]
    if end is not None:
        d = d[d["timestamp"] <= pd.Timestamp(end) + pd.Timedelta(hours=23)]
    if len(d) < 24:
        raise ValueError("Fewer than 24 records in the selected period.")
    if mode == "peak":
        daily_max = d.set_index("timestamp")["demand_kw"].resample("D").max()
        day = daily_max.idxmax().date()
        sel = d[d["timestamp"].dt.date == day].head(24)
        if len(sel) < 24:
            raise ValueError("The peak day has fewer than 24 hourly records.")
        sel = sel.copy()
        sel["hour"] = sel["timestamp"].dt.hour
        return sel.reset_index(drop=True)
    g = d.assign(hour=d["timestamp"].dt.hour).groupby("hour")
    out = g["demand_kw"].mean().to_frame("demand_kw")
    for opt in ("demand_kvar", "tariff_rs_per_kwh", "temperature_c"):
        if opt in d.columns:
            out[opt] = g[opt].mean()
    return out.reset_index()


_HOURLY_SHAPE = np.array([0.72, 0.68, 0.65, 0.64, 0.66, 0.72, 0.82, 0.90, 0.93, 0.92,
                          0.90, 0.90, 0.88, 0.86, 0.85, 0.87, 0.92, 0.99, 1.06, 1.10,
                          1.06, 0.96, 0.85, 0.76])


def generate_synthetic(years: int = 5, seed: int = 7, start: str = "2019-01-01",
                       base_kw: float = 2600.0):
    """SYNTHETIC demonstration data. Never present this as real measurements."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=years * 8760, freq="h")
    hour = idx.hour.to_numpy()
    dow = idx.dayofweek.to_numpy()
    doy = idx.dayofyear.to_numpy()
    year_i = (idx - idx[0]).days.to_numpy() // 365
    seasonal = 1.0 + 0.15 * np.sin(2 * np.pi * (doy - 105) / 365.25)
    weekly = np.where(dow >= 5, 0.90, 1.0)
    growth = 1.015 ** year_i
    noise = 1.0 + rng.normal(0, 0.03, len(idx))
    heat = 1.0 + (rng.random(len(idx)) < 0.008) * rng.uniform(0.08, 0.18, len(idx))
    demand = base_kw * _HOURLY_SHAPE[hour] * seasonal * weekly * growth * noise * heat
    kvar = demand * np.tan(np.arccos(0.92))
    tou = np.where((hour >= 18) & (hour <= 23), 9.0,
                   np.where((hour >= 6) & (hour <= 17), 7.0, 4.5))
    temp = (25.0 + 13.0 * np.sin(2 * np.pi * (doy - 105) / 365.25)
            + 4.0 * np.sin(2 * np.pi * (hour - 9) / 24) + rng.normal(0, 1.5, len(idx)))
    df = pd.DataFrame({
        "timestamp": idx, "demand_kw": np.round(demand, 1), "demand_kvar": np.round(kvar, 1),
        "tariff_rs_per_kwh": tou, "temperature_c": np.round(temp, 1)})
    meta = {"synthetic": True,
            "generator": f"engine.data.generate_synthetic(years={years}, seed={seed})",
            "base_kw": base_kw}
    return df, meta


def dataset_fingerprint(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(str(df.shape).encode())
    h.update(str(list(df.columns)).encode())
    if len(df):
        h.update(pd.util.hash_pandas_object(df, index=False).values.tobytes())
    return h.hexdigest()[:16]


if __name__ == "__main__":
    years = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    os.makedirs(out_dir, exist_ok=True)
    df, meta = generate_synthetic(years=years)
    path = os.path.join(out_dir, f"synthetic_demand_{years}y_hourly.csv")
    df.to_csv(path, index=False)
    with open(os.path.join(out_dir, "SYNTHETIC_DATA_NOTICE.txt"), "w") as fh:
        fh.write("This dataset is SYNTHETIC, generated by engine/data.py for demonstration "
                 f"and testing.\n{meta}\nIt must never be presented as real-world measurements.\n")
    print(f"Wrote {os.path.abspath(path)} ({len(df):,} rows) + SYNTHETIC_DATA_NOTICE.txt")
