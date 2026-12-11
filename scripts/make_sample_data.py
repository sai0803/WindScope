"""Generate synthetic but realistic sample data so the repo runs without client data.

Outputs (data/):
  sample_mast.csv          15 months of 10-min met mast data, 3 heights, with injected faults
  sample_reference.csv     20 years of hourly reanalysis-like data at 100 m (for long-term correction)
  power_curves/*.csv       two generic turbine power curves (not OEM data)

Climate is loosely modelled on a South Indian inland site: strong SW monsoon
(Jun-Aug, from ~255 deg), weaker NE monsoon (Nov-Feb, from ~75 deg), calm
transition months, high night-time shear.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, weibull_min

OUT = Path(__file__).resolve().parents[1] / "data"
rng = np.random.default_rng(42)

MONTHLY_MEAN_100 = np.array([4.8, 4.3, 3.8, 4.0, 5.4, 7.6, 8.4, 7.8, 6.0, 4.1, 4.3, 4.9])


def ar1(n, phi, rng):
    e = rng.standard_normal(n) * np.sqrt(1 - phi ** 2)
    x = np.empty(n)
    x[0] = rng.standard_normal()
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def reference_series():
    idx = pd.date_range("2006-01-01", "2025-12-31 23:00", freq="h")
    n = len(idx)
    month = idx.month.values
    hour = idx.hour.values
    year_factor = pd.Series(rng.normal(1.0, 0.045, idx.year.nunique()), index=sorted(idx.year.unique()))
    mean = MONTHLY_MEAN_100[month - 1] * year_factor.reindex(idx.year).values
    mean = mean * (1 + 0.08 * np.cos(2 * np.pi * (hour - 15) / 24))  # reanalysis diurnal: afternoon peak
    k = np.where((month >= 6) & (month <= 8), 3.2, 2.3)
    u = norm.cdf(ar1(n, 0.97, rng))
    ws = weibull_min.ppf(u, k) * mean / weibull_min.mean(k)
    sw = (month >= 5) & (month <= 9)
    ne = (month >= 11) | (month <= 2)
    base = np.where(sw, 255, np.where(ne, 75, rng.choice([255, 75, 180], n)))
    wd = (base + 25 * ar1(n, 0.98, rng) + rng.normal(0, 8, n)) % 360
    t = 27 + 4 * np.cos(2 * np.pi * (month - 5) / 12) + 4 * np.cos(2 * np.pi * (hour - 15) / 24)
    return pd.DataFrame({"WS_100": ws.round(2), "WD_100": wd.round(1), "T_2": t.round(1)}, index=idx)


def mast_series(ref):
    idx = pd.date_range("2024-10-01", "2025-12-31 23:50", freq="10min")
    n = len(idx)
    r = ref.reindex(idx).interpolate(limit=6)
    hour = idx.hour.values + idx.minute.values / 60
    month = idx.month.values
    # site is windier than the grid cell, more so in the monsoon sector (ridge speed-up)
    speedup = np.where(np.abs(((r["WD_100"].values - 255 + 180) % 360) - 180) < 45, 1.15, 1.05)
    turb = 1 + 0.06 * ar1(n, 0.85, rng)
    ws100 = np.clip(r["WS_100"].values * speedup * turb, 0, None)
    alpha = 0.12 + 0.16 * (np.cos(2 * np.pi * (hour - 2) / 24) + 1) / 2 + rng.normal(0, 0.03, n)
    ws120 = ws100 * (120 / 100) ** alpha
    ws80 = ws100 * (80 / 100) ** alpha
    ti = 0.07 + 0.9 / (ws100 + 2) + 0.04 * (np.cos(2 * np.pi * (hour - 14) / 24) + 1) / 2
    t = 26 + 4 * np.cos(2 * np.pi * (month - 5) / 12) + 5 * np.cos(2 * np.pi * (hour - 15) / 24) - 0.7
    p = 955 + 4 * np.cos(2 * np.pi * (month - 1) / 12) + rng.normal(0, 0.6, n)
    df = pd.DataFrame({
        "WS_120": ws120, "WS_120_SD": ws120 * ti * rng.uniform(0.9, 1.1, n),
        "WS_100": ws100, "WS_100_SD": ws100 * ti * rng.uniform(0.9, 1.1, n),
        "WS_80": ws80, "WS_80_SD": ws80 * ti * 1.05 * rng.uniform(0.9, 1.1, n),
        "WD_118": (r["WD_100"].values + rng.normal(0, 4, n)) % 360,
        "T_115": t + rng.normal(0, 0.3, n),
        "P_110": p,
    }, index=idx).round(2)

    # injected faults, so QC has something to find
    df.loc["2025-02-10":"2025-02-12", "WS_100"] = 4.31                      # stuck anemometer
    df.loc["2025-03-05":"2025-03-07", "WD_118"] = 212.0                     # stuck vane
    spikes = rng.choice(n, 25, replace=False)
    df.iloc[spikes, df.columns.get_loc("WS_80")] = rng.uniform(45, 60, 25)  # out of range spikes
    df.loc["2025-04-18":"2025-04-22 12:00"] = np.nan                        # logger outage
    df.loc["2025-07-03 06:00":"2025-07-03 18:00", "WS_120"] = df.loc["2025-07-03 06:00":"2025-07-03 18:00", "WS_120"] * 0.3  # damaged cup
    df.loc["2025-09-14":"2025-09-24", ["T_115"]] = -99.0                     # sensor error code
    drop = rng.choice(n, 400, replace=False)
    df = df.drop(df.index[drop])                                             # missing records
    df.index.name = "Timestamp"
    return df


def generic_curve(rated_kw, diameter, cut_in=3.0, cut_out=25.0, cp=0.46, n=10):
    v = np.arange(0, 30.5, 0.5)
    area = np.pi * (diameter / 2) ** 2
    p_aero = 0.5 * 1.225 * area * v ** 3 * cp / 1e3
    with np.errstate(divide="ignore"):
        p = np.where(p_aero > 0, (p_aero ** -n + rated_kw ** -n) ** (-1 / n), 0)
    p = np.where((v < cut_in) | (v > cut_out), 0, p)
    return pd.DataFrame({"ws": v, "power_kw": p.round(0)})


if __name__ == "__main__":
    (OUT / "power_curves").mkdir(parents=True, exist_ok=True)
    ref = reference_series()
    ref.round(2).rename_axis("Timestamp").to_csv(OUT / "sample_reference.csv")
    mast_series(ref).to_csv(OUT / "sample_mast.csv")
    generic_curve(3300, 140).to_csv(OUT / "power_curves" / "Generic_3.3MW_D140.csv", index=False)
    generic_curve(5000, 170, cut_in=2.5).to_csv(OUT / "power_curves" / "Generic_5.0MW_D170.csv", index=False)
    print("written to", OUT)
