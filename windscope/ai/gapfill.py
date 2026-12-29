"""ML gap filling for the top anemometer.

QC removes records; long gaps bias seasonal means and AEP. Classic fix:
fill the top sensor from a lower one with a fixed ratio (or the measured shear).
Here a gradient boosting model learns the top speed from the lower sensors,
direction, time of day, month and the reference series, so it captures
stability (day/night shear) and direction effects the ratio cannot.

Evaluation is the important part: blocks of valid data are hidden on purpose,
filled by both methods, and scored against the truth. Only blocks, not random
single records, because real gaps are blocks and neighbouring 10-min values
are highly correlated (random holes would flatter any method).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ..io import channels


def build_features(df: pd.DataFrame, target: str, ref: pd.DataFrame | None = None, ref_ws: str | None = None) -> pd.DataFrame:
    ws = channels(df, "WS")
    wd = channels(df, "WD")
    X = pd.DataFrame(index=df.index)
    for h, c in ws.items():
        if c != target:
            X[c] = df[c]
            if c + "_SD" in df:
                X[c + "_TI"] = df[c + "_SD"] / df[c].where(df[c] > 1)
    if wd:
        d = np.deg2rad(df[wd[max(wd)]])
        X["wd_sin"], X["wd_cos"] = np.sin(d), np.cos(d)
    X["hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24)
    X["month"] = df.index.month
    if ref is not None and ref_ws:
        X["ref_ws"] = ref[ref_ws].reindex(df.index, method="ffill", limit=6)
    return X


def ratio_fill(df: pd.DataFrame, target: str, source: str) -> pd.Series:
    """Baseline: top = source * mean(top/source) over concurrent valid data."""
    both = df[[target, source]].dropna()
    k = both[target].mean() / both[source].mean()
    return df[source] * k


def fit_model(X: pd.DataFrame, y: pd.Series, random_state: int = 0) -> HistGradientBoostingRegressor:
    ok = y.notna()
    # HistGradientBoosting handles NaN in features natively, useful when a second sensor is also down
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=random_state).fit(X[ok], y[ok])


def fill(df: pd.DataFrame, target: str, ref: pd.DataFrame | None = None, ref_ws: str | None = None) -> tuple[pd.Series, pd.Series]:
    """Return (filled series, boolean mask of filled records)."""
    X = build_features(df, target, ref, ref_ws)
    model = fit_model(X, df[target])
    gap = df[target].isna() & X.drop(columns=["hour_sin", "hour_cos", "month"]).notna().any(axis=1)
    out = df[target].copy()
    if gap.any():
        out[gap] = np.clip(model.predict(X[gap]), 0, None)
    return out, gap


def evaluate(df: pd.DataFrame, target: str, ref: pd.DataFrame | None = None, ref_ws: str | None = None,
             n_blocks: int = 40, block_len: int = 36, seed: int = 0) -> pd.DataFrame:
    """Hide n_blocks of block_len records (6 h at 10-min), fill, score both methods."""
    rng = np.random.default_rng(seed)
    valid = df[target].notna().values
    starts = [s for s in rng.permutation(len(df) - block_len) if valid[s:s + block_len].all()][:n_blocks]
    hide = np.zeros(len(df), bool)
    for s in starts:
        hide[s:s + block_len] = True
    truth = df[target][hide]
    work = df.copy()
    work.loc[hide, target] = np.nan

    X = build_features(work, target, ref, ref_ws)
    model = fit_model(X, work[target])
    ml = pd.Series(model.predict(X[hide]), index=truth.index)
    ws = channels(df, "WS")
    if not starts:
        raise ValueError(f"{target} has no unbroken {block_len}-record block to test on")
    if len(ws) < 2:
        raise ValueError("gap filling needs a second anemometer height to fill from")
    lower = ws[sorted(h for h in ws if ws[h] != target)[-1]]
    base = ratio_fill(work, target, lower)[hide]

    rows = {}
    for name, pred in (("ratio_baseline", base), ("gradient_boosting", ml)):
        e = (pred - truth).dropna()
        rows[name] = {"rmse": float(np.sqrt((e ** 2).mean())), "mae": float(e.abs().mean()),
                      "bias": float(e.mean()), "r2": float(1 - (e ** 2).sum() / ((truth - truth.mean()) ** 2).sum()),
                      "n": int(len(e))}
    return pd.DataFrame(rows).T
