"""Make the synthetic demo files in data/. No client or employer data is used.

sample_symphonie_export.txt     one year from a made-up mast in NRG SymphoniePRO layout, with planted faults
sample_park_result.txt          made-up WindPRO PARK "Result to file" for 48 WTGs in 3 phases, one pair too close on purpose
power_curves/Generic_5.0MW_D170.csv  a generic curve, not an OEM one

The climate is loosely that of a South Indian inland site: strong SW monsoon from about 255 deg, weaker NE monsoon from
about 75 deg, high shear at night.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, weibull_min

OUT = Path(__file__).resolve().parents[1] / "data"
rng = np.random.default_rng(42)
rng2 = np.random.default_rng(11)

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


SENSORS = [  # channel, type, description, height, bearing, slope, offset, units, column stem
    (1, "Anemometer", "Generic Class 1 cup", 120, 330, 0.7650, 0.3500, "m/s", "Anem_120.00m_NNW"),
    (2, "Anemometer", "Generic Class 1 cup", 120, 150, 0.7650, 0.3500, "m/s", "Anem_120.00m_SSE"),
    (3, "Anemometer", "Generic Class 1 cup", 100, 330, 0.7650, 0.3500, "m/s", "Anem_100.00m_NNW"),
    (4, "Anemometer", "Generic Class 1 cup", 80, 150, 0.7650, 0.3500, "m/s", "Anem_80.00m_SSE"),
    (13, "Vane", "Generic vane", 118, 330, 144.0, 0.0, "Deg", "Vane_118.00m_NNW"),
    (16, "Analog", "Generic temperature", 115, 150, 44.7436, -40.8555, "C", "Analog_115.00m_SSE"),
    (17, "Analog", "Generic barometer", 110, 330, 217.9, 107.0, "mb", "Analog_110.00m_NNW"),
]


def symphonie():
    m = mast_series(reference_series())
    m = m.loc["2024-10-01":"2025-09-30"]
    m = m.reindex(pd.date_range(m.index[0], m.index[-1], freq="10min")).interpolate(limit=3)
    wd = m["WD_118"]
    # mast shadow: an anemometer downwind of the lattice reads ~12 % low within +-30 deg of the shadow axis
    def shadow(bearing):
        diff = np.abs((wd - (bearing + 180) + 180) % 360 - 180)
        return np.where(diff < 30, 1 - 0.12 * np.cos(np.radians(diff * 3)), 1.0)
    a = m["WS_120"] * shadow(330) * rng2.normal(1, 0.005, len(m))
    b = m["WS_120"] * shadow(150) * rng2.normal(1, 0.005, len(m))
    cols = {
        "Anem_120.00m_NNW": a, "Anem_120.00m_SSE": b, "Anem_100.00m_NNW": m["WS_100"] * shadow(330) ** 0,
        "Anem_80.00m_SSE": m["WS_80"].clip(upper=40), "Vane_118.00m_NNW": wd,
        "Analog_115.00m_SSE": m["T_115"].where(m["T_115"] > -50), "Analog_110.00m_NNW": m["P_110"]}
    sd = {"Anem_120.00m_NNW": m["WS_120_SD"], "Anem_120.00m_SSE": m["WS_120_SD"], "Anem_100.00m_NNW": m["WS_100_SD"],
          "Anem_80.00m_SSE": m["WS_80_SD"]}
    # faults: 120 m SSE boom dead for 9 days, barometer dead for 6 days
    dead = (m.index >= "2025-06-02") & (m.index < "2025-06-11")
    cols["Anem_120.00m_SSE"] = cols["Anem_120.00m_SSE"].where(~dead, 0.3500)
    sd["Anem_120.00m_SSE"] = sd["Anem_120.00m_SSE"].where(~dead, 0.0)
    baro_dead = (m.index >= "2025-03-10") & (m.index < "2025-03-16")
    cols["Analog_110.00m_NNW"] = cols["Analog_110.00m_NNW"].where(~baro_dead, 107.0)

    # 80 m boom: no signal for 6 h, back for 6 h, for four weeks. The readings in between are a judgement call
    n = np.arange(len(m))
    loose = (m.index >= "2025-08-04") & (m.index < "2025-09-01") & ((n // 36) % 2 == 0)
    cols["Anem_80.00m_SSE"] = cols["Anem_80.00m_SSE"].where(~loose, 0.3500)
    sd["Anem_80.00m_SSE"] = sd["Anem_80.00m_SSE"].where(~loose, 0.0)

    ch = {s[8]: s[0] for s in SENSORS}
    units = {s[8]: s[7] for s in SENSORS}
    out = pd.DataFrame(index=m.index)
    for stem, series in cols.items():
        pre = f"Ch{ch[stem]}_{stem}"
        u = units[stem]
        out[f"{pre}_Avg_{u}"] = series
        if stem in sd:
            out[f"{pre}_SD_{u}"] = sd[stem]
            out[f"{pre}_Min_{u}"] = (series - 2 * sd[stem]).clip(lower=0)
            out[f"{pre}_Max_{u}"] = series + 2.5 * sd[stem]
        elif stem.startswith("Vane"):
            out[f"{pre}_SD_{u}"] = 8.0
        else:
            out[f"{pre}_SD_{u}"] = 0.1
    out = out.round(6)
    out.index = out.index.strftime("%Y-%m-%d %H:%M:%S")

    head = ["NRG Systems SymphoniePRO Desktop Application", "Export version:\t3", "", "Site Properties",
            "Site Description:\tdemo_site", "Project:\tWindScope demo", "Coordinate System:\tWGS84",
            "Latitude:\t11.20000", "Longitude:\t77.90000", "Elevation:\t300", "Time Zone:\tUTC+5:30", "Site Units:\tSI",
            "", "Sensor History"]
    for c, t, d, h, b, sl, of, u, _ in SENSORS:
        head += [f"Channel:\t{c}", "Effective Date:\t2024-10-01 00:00:00", f"Type:\t{t}", f"Description:\t{d}",
                 f"Height:\t{h:.2f}", f"Bearing:\t{b:.2f}", f"Scale Factor:\t{sl}", f"Offset:\t{of}", f"Units:\t{u}", ""]
    head += ["Data"]
    (OUT / "sample_symphonie_export.txt").write_text("\n".join(head) + "\n" + out.to_csv(sep="\t", index_label="Timestamp"))


def park():
    """48 WTGs on a loose grid in UTM-like coordinates, gross from a generic 5 MW curve."""
    pc = pd.read_csv(OUT / "power_curves" / "Generic_5.0MW_D170.csv")
    labels, xs, ys = [], [], []
    k = 0
    for p, (x0, y0) in enumerate([(400000, 1240000), (408000, 1236000), (404000, 1246000)], start=1):
        for i in range(16):
            k += 1
            labels.append(f"DEMO_P{p}_T{i + 1:02d}")
            xs.append(x0 + (i % 4) * 1700 + rng2.normal(0, 50))
            ys.append(y0 + (i // 4) * 1150 + rng2.normal(0, 50))
    xs[5], ys[5] = xs[4] + 520, ys[4] + 150          # deliberately too close
    n = len(labels)
    z = rng2.uniform(80, 180, n)
    ws = 6.6 + 0.004 * (z - 120) + rng2.normal(0, 0.06, n)
    v = np.linspace(0, 30, 3001)
    gross = []
    for w in ws:
        A = w / 0.8862
        f = weibull_min.pdf(v, 2.1, scale=A)
        gross.append(np.trapezoid(np.interp(v, pc["ws"], pc["power_kw"]) * f, v) * 8766 / 1000)
    gross = np.array(gross)
    gross[30] *= 0.86                                  # one WTG with an odd gross (wrong curve?)
    wake = np.clip(rng2.gamma(4, 1.6, n), 1, 16)
    eff = 100 - wake
    df = pd.DataFrame({"Label": range(1, n + 1), "East": np.round(xs, 1), "North": np.round(ys, 1), "Z": np.round(z, 1),
                       "Hub height": 140, "Rotor diameter": 170, "User label": labels,
                       "Result": np.round(gross * eff / 100, 3), "Efficiency": np.round(eff, 4),
                       "Free mean wind speed": np.round(ws, 2)})
    units = ["", "[m]", "[m]", "[m]", "[m]", "[m]", "", "[MWh/y]", "[%]", "[m/s]"]
    txt = "Name:\tDemo_Layout\tUTM WGS84 Zone 44\n" + "\t".join(df.columns) + "\n" + "\t".join(units) + "\n"
    txt += df.to_csv(sep="\t", index=False, header=False)
    (OUT / "sample_park_result.txt").write_text(txt)
    return df


if __name__ == "__main__":
    (OUT / "power_curves").mkdir(parents=True, exist_ok=True)
    generic_curve(5000, 170, cut_in=2.5).to_csv(OUT / "power_curves" / "Generic_5.0MW_D170.csv", index=False)
    symphonie()
    park()
    print("written to", OUT)
