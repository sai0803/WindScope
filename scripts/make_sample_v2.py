"""Synthetic V2 samples, safe to publish (no client or employer data).

data/sample_symphonie_export.txt  NRG SymphoniePRO-style export of the synthetic mast: two 120 m booms
                                  (330 / 150 deg) with mast shadow, a boom that goes dead (reads the
                                  calibration offset), a dead barometer period, local time UTC+5:30.
data/sample_park_result.txt       WindPRO PARK 'Result to file'-style table for 48 WTGs in 3 phases with a
                                  generic 5 MW turbine, including one pair placed too close on purpose.
data/sample_appendix_flawed.xlsx  appendix built with the usual hand-made layout, with a P-table label shift
                                  and a short formula range, for the workbook checker demo.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data"
rng = np.random.default_rng(11)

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
    m = pd.read_csv(OUT / "sample_mast.csv", parse_dates=["Timestamp"], index_col="Timestamp")
    m = m.loc["2024-10-01":"2025-09-30"]
    m = m.reindex(pd.date_range(m.index[0], m.index[-1], freq="10min")).interpolate(limit=3)
    wd = m["WD_118"]
    # mast shadow: an anemometer downwind of the lattice reads ~12 % low within +-30 deg of the shadow axis
    def shadow(bearing):
        diff = np.abs((wd - (bearing + 180) + 180) % 360 - 180)
        return np.where(diff < 30, 1 - 0.12 * np.cos(np.radians(diff * 3)), 1.0)
    a = m["WS_120"] * shadow(330) * rng.normal(1, 0.005, len(m))
    b = m["WS_120"] * shadow(150) * rng.normal(1, 0.005, len(m))
    cols = {
        "Anem_120.00m_NNW": a, "Anem_120.00m_SSE": b, "Anem_100.00m_NNW": m["WS_100"] * shadow(330) ** 0,
        "Anem_80.00m_SSE": m["WS_80"].clip(upper=40), "Vane_118.00m_NNW": wd,
        "Analog_115.00m_SSE": m["T_115"].where(m["T_115"] > -50), "Analog_110.00m_NNW": m["P_110"]}
    sd = {"Anem_120.00m_NNW": m["WS_120_SD"], "Anem_120.00m_SSE": m["WS_120_SD"], "Anem_100.00m_NNW": m["WS_100_SD"],
          "Anem_80.00m_SSE": m["WS_80_SD"]}
    # faults: SSE boom dead for 9 days, barometer dead for 6 days
    dead = (m.index >= "2025-06-02") & (m.index < "2025-06-11")
    cols["Anem_120.00m_SSE"] = cols["Anem_120.00m_SSE"].where(~dead, 0.3500)
    sd["Anem_120.00m_SSE"] = sd["Anem_120.00m_SSE"].where(~dead, 0.0)
    baro_dead = (m.index >= "2025-03-10") & (m.index < "2025-03-16")
    cols["Analog_110.00m_NNW"] = cols["Analog_110.00m_NNW"].where(~baro_dead, 107.0)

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
            xs.append(x0 + (i % 4) * 1700 + rng.normal(0, 50))
            ys.append(y0 + (i // 4) * 1150 + rng.normal(0, 50))
    xs[5], ys[5] = xs[4] + 520, ys[4] + 150          # deliberately too close
    n = len(labels)
    z = rng.uniform(80, 180, n)
    ws = 6.6 + 0.004 * (z - 120) + rng.normal(0, 0.06, n)
    from scipy.stats import weibull_min
    v = np.linspace(0, 30, 3001)
    gross = []
    for w in ws:
        A = w / 0.8862
        f = weibull_min.pdf(v, 2.1, scale=A)
        gross.append(np.trapezoid(np.interp(v, pc["ws"], pc["power_kw"]) * f, v) * 8766 / 1000)
    gross = np.array(gross)
    gross[30] *= 0.86                                  # one WTG with an odd gross (wrong curve?)
    wake = np.clip(rng.gamma(4, 1.6, n), 1, 16)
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


def flawed_appendix():
    """Hand-built-style appendix with two classic errors, for the workbook checker."""
    import openpyxl
    import sys
    sys.path.insert(0, str(ROOT))
    from windscope.eya import park as P, cascade, excel
    d = P.read(OUT / "sample_park_result.txt")
    inp = cascade.EYAInputs(site_name="Demo site", turbine="Generic 5.0 MW", rated_mw=5.0, hub_height=140)
    wb = openpyxl.load_workbook(__import__("io").BytesIO(excel.build(cascade.per_wtg(d, inp), inp)))
    ws = wb.worksheets[0]
    first = next(r for r in range(1, ws.max_row + 1) if ws[f"B{r}"].value == d["label"].iloc[0])
    last = first + len(d) - 1
    for r in range(first + 20, last + 1):              # P-table labels shifted by one after a paste
        ws[f"M{r}"] = d["label"].iloc[min(r - first + 1, len(d) - 1)]
    ws["K13"] = f"=SUM(F{first}:F{last - 3})/1000"     # gross total misses the last 3 WTGs
    for r in range(first, last + 1):
        ws[f"J{r}"] = f"=I{r}*100/(5*8766)"
    wb.save(OUT / "sample_appendix_flawed.xlsx")


if __name__ == "__main__":
    symphonie()
    park()
    flawed_appendix()
    print("written")
