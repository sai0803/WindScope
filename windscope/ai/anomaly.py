"""Power curve anomaly detection on turbine SCADA.

Hybrid of physics rules and unsupervised ML, which is how it is done in
practice: rules for the failure modes you can define exactly (zero output
with wind, a flat power plateau), ML for everything that just looks wrong.

1. Robust empirical power curve: binned median, refitted after removing outliers.
2. Residual z-score per record, scaled by the bin's MAD.
3. Rolling features (1 h, 1 day) so sustained shifts stand out from noise.
4. IsolationForest on the feature set to score unusual records.
5. Rules turn scores into categories engineers act on, and lost energy is
   counted per category.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

CATEGORIES = ["downtime", "curtailment", "underperformance", "overperformance_or_sensor", "outlier"]


@dataclass
class AnomalyConfig:
    bin_width: float = 0.5
    cut_in: float = 3.0
    z_point: float = 3.0         # single-record residual threshold
    z_sustained: float = 0.8     # 1-day rolling median z threshold (informative records only)
    plateau_rel_std: float = 0.01
    contamination: float = 0.03  # IsolationForest expected outlier share
    random_state: int = 0


def read_scada(source) -> pd.DataFrame:
    """Turbine SCADA export with loosely matched names: wind speed and active power, optional pitch and rotor speed."""
    from ..ingest.mast_file import read_columns
    df = read_columns(source)
    skip = re.compile(r"(?<![a-z])(min|max|std|stdev|sd|dev|reactive|setpoint|theor\w*|expected|direction|dir)(?![a-z])")
    want = {"wind_speed": r"wind.?speed|windspeed|(?<![a-z])ws(?![a-z])", "power_kw": r"active.?power|power|(?<![a-z])kw(?![a-z])",
            "pitch_deg": r"pitch|blade.?angle", "rotor_rpm": r"rotor.?(speed|rpm)|(?<![a-z])rpm(?![a-z])"}
    out = {}
    for key, pat in want.items():
        c = next((c for c in df if re.search(pat, c.lower().replace("_", " ")) and not skip.search(c.lower().replace("_", " "))), None)
        if c is not None:
            out[key] = df[c]
            if key == "power_kw" and re.search(r"(?<![a-z])mw(?![a-z])", c.lower().replace("_", " ")):
                out[key] = df[c] * 1000
            elif key == "power_kw" and re.search(r"[\[( ]w[\]) ]?$", c.lower().replace("_", " ")):
                out[key] = df[c] / 1000
    missing = [k for k in ("wind_speed", "power_kw") if k not in out]
    if missing:
        raise ValueError(f"No column found for {' and '.join(missing)}. The file has: {', '.join(map(str, df.columns[:12]))}")
    return pd.DataFrame(out)


def empirical_curve(ws: pd.Series, p: pd.Series, rated: float, cfg: AnomalyConfig, n_iter: int = 3) -> pd.DataFrame:
    """Binned median curve and robust spread, refitted after dropping |z| > 3."""
    keep = ~((p < 0.01 * rated) & (ws > cfg.cut_in + 0.5))
    bins = (ws / cfg.bin_width).round() * cfg.bin_width
    for _ in range(n_iter):
        g = p[keep].groupby(bins[keep])
        curve = pd.DataFrame({"median": g.median(), "mad": g.apply(lambda x: (x - x.median()).abs().median() * 1.4826),
                              "n": g.size()})
        curve = curve[curve["n"] >= 10]
        curve["mad"] = curve["mad"].clip(lower=0.01 * rated)   # floor so flat regions don't explode z
        exp = np.interp(ws, curve.index, curve["median"])
        sd = np.interp(ws, curve.index, curve["mad"])
        keep = keep & (np.abs((p - exp) / sd) < 3)
    return curve


def features(df: pd.DataFrame, curve: pd.DataFrame, rated: float) -> pd.DataFrame:
    ws, p = df["wind_speed"], df["power_kw"]
    exp = pd.Series(np.interp(ws, curve.index, curve["median"]), index=df.index)
    sd = pd.Series(np.interp(ws, curve.index, curve["mad"]), index=df.index)
    z = (p - exp) / sd
    # sustained shifts are judged only where power is sensitive to performance:
    # partial load, above cut-in, not at rated and not stopped
    # plateau test looks both ways so the first and last records of a curtailed block are caught
    back = p.rolling("1h").std()
    fwd = p[::-1].rolling(6, min_periods=3).std()[::-1]
    p_std_1h = np.minimum(back, fwd) / rated
    informative = (ws > 4.5) & (p > 0.05 * rated) & (p < 0.9 * rated)
    # keep obvious plateaus (curtailment) out, or one curtailed evening drags the whole day
    informative &= ~((p_std_1h < 0.01) & (z < -3))
    zi = z.where(informative)
    f = pd.DataFrame({
        "ws": ws, "p_norm": p / rated, "expected_kw": exp, "resid_norm": (p - exp) / rated, "z": z,
        "z_1h": z.rolling("1h").median(), "z_1d": zi.rolling("1D", center=True, min_periods=12).median().ffill(limit=144),
        "p_std_1h": p_std_1h,
    }, index=df.index)
    for c in ("pitch_deg", "rotor_rpm"):
        if c in df:
            f[c] = df[c]
    return f


def detect(df: pd.DataFrame, rated: float, cfg: AnomalyConfig | None = None) -> pd.DataFrame:
    """Return the input with expected power, scores and a category per record."""
    cfg = cfg or AnomalyConfig()
    df = df.dropna(subset=["wind_speed", "power_kw"])
    if len(df) < 500:
        raise ValueError(f"only {len(df)} records have both wind speed and power; at least 500 are needed")
    curve = empirical_curve(df["wind_speed"], df["power_kw"], rated, cfg)
    if curve.empty:
        raise ValueError("no power curve could be fitted: check the rated power and that wind speed is in m/s and power in kW")
    f = features(df, curve, rated)

    cols = [c for c in ["ws", "p_norm", "resid_norm", "z_1h", "z_1d", "p_std_1h", "pitch_deg", "rotor_rpm"] if c in f]
    X = f[cols].fillna(0).values
    iso = IsolationForest(n_estimators=200, contamination=cfg.contamination, random_state=cfg.random_state).fit(X)
    f["iso_score"] = -iso.score_samples(X)          # higher = more anomalous
    f["iso_flag"] = iso.predict(X) == -1

    ws, p = f["ws"], f["p_norm"] * rated
    cat = pd.Series("normal", index=f.index, dtype=object)
    operating = ws > cfg.cut_in + 0.5
    down = operating & (p < 0.01 * rated)
    plateau = (f["p_std_1h"] < cfg.plateau_rel_std) & (f["p_norm"].between(0.15, 0.95)) & (f["z"] < -cfg.z_point)
    under = operating & (f["z_1d"] < -cfg.z_sustained) & (f["z"] < 0)
    over = operating & (f["z_1d"] > cfg.z_sustained) & (f["z"] > 0)
    point = operating & (f["z"].abs() > cfg.z_point) & f["iso_flag"]

    # order matters: the most specific rule wins
    cat[point] = "outlier"
    cat[over] = "overperformance_or_sensor"
    cat[under] = "underperformance"
    cat[plateau] = "curtailment"
    cat[down] = "downtime"
    f["category"] = cat
    f["lost_kw"] = (f["expected_kw"] - p).clip(lower=0).where(cat.isin(["downtime", "curtailment", "underperformance"]), 0)
    out = df.join(f[["expected_kw", "z", "z_1d", "iso_score", "iso_flag", "category", "lost_kw"]])
    out.attrs["curve"] = curve
    return out


def lost_energy(result: pd.DataFrame) -> pd.DataFrame:
    """MWh lost per category (expected minus actual, only where output was below expectation)."""
    step_h = result.index.to_series().diff().mode().iloc[0] / pd.Timedelta("1h")
    g = result.groupby("category")
    out = pd.DataFrame({"records": g.size(), "hours": g.size() * step_h, "lost_mwh": g["lost_kw"].sum() * step_h / 1e3})
    return out.drop(index="normal", errors="ignore").sort_values("lost_mwh", ascending=False)


def score(result: pd.DataFrame, truth_col: str = "truth") -> pd.DataFrame:
    """Precision / recall per category against known labels (synthetic data only)."""
    mapping = {"sensor_drift": "overperformance_or_sensor"}
    t = result[truth_col].replace(mapping)
    rows = {}
    for c in ["downtime", "curtailment", "underperformance", "overperformance_or_sensor"]:
        pred, true = result["category"] == c, t == c
        tp = (pred & true).sum()
        rows[c] = {"true_records": int(true.sum()), "flagged": int(pred.sum()),
                   "precision": tp / pred.sum() if pred.sum() else np.nan,
                   "recall": tp / true.sum() if true.sum() else np.nan}
    pred_any, true_any = result["category"] != "normal", t != "normal"
    tp = (pred_any & true_any).sum()
    rows["any_anomaly"] = {"true_records": int(true_any.sum()), "flagged": int(pred_any.sum()),
                           "precision": tp / pred_any.sum(), "recall": tp / true_any.sum()}
    return pd.DataFrame(rows).T
