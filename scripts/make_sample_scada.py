"""Synthetic 10-min SCADA for one turbine with labelled faults, for the anomaly detection module.

Labels are kept in a 'truth' column so the detector can be scored with
precision and recall. Real SCADA has no such column, which is exactly why the
detector is unsupervised: the labels are only used for evaluation.
"""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data"
rng = np.random.default_rng(7)


def main():
    pc = pd.read_csv(OUT / "power_curves" / "Generic_3.3MW_D140.csv")
    mast = pd.read_csv(OUT / "sample_mast.csv", parse_dates=["Timestamp"], index_col="Timestamp")
    v = mast["WS_100"].clip(0, 30).interpolate(limit=12).loc["2025-01-01":"2025-12-31"]
    v = v.where(v.between(0, 30)).dropna()
    n = len(v)
    ws = (v * rng.normal(1.0, 0.03, n)).to_numpy().copy()          # nacelle anemometer, not the mast
    p_ideal = np.interp(ws, pc["ws"], pc["power_kw"], left=0, right=0)
    p = p_ideal * rng.normal(1.0, 0.035, n)
    p = np.clip(p, 0, 3300)
    rated = 3300
    pitch = np.where(ws > 10.5, (ws - 10.5) * 1.8, 0) + rng.normal(0, 0.3, n)
    rpm = np.clip(4 + ws * 0.9, 4, 11.5) * (ws > 2.8) + rng.normal(0, 0.1, n)
    truth = np.array(["normal"] * n, dtype=object)
    idx = v.index

    def window(a, b):
        return (idx >= pd.Timestamp(a)) & (idx < pd.Timestamp(b))

    # grid curtailment: setpoint 1800 kW during monsoon evenings for some days
    curt = np.zeros(n, bool)
    for day in pd.date_range("2025-06-05", "2025-08-25", freq="9D"):
        curt |= window(day + pd.Timedelta("17h"), day + pd.Timedelta("23h"))
    curt &= p > 1800
    p[curt] = 1800 + rng.normal(0, 15, curt.sum())
    pitch[curt] += 4
    truth[curt] = "curtailment"

    # underperformance: pitch misalignment, -12% power above 5 m/s for 3 weeks
    under = window("2025-03-10", "2025-03-31") & (ws > 5) & (p < rated * 0.97)
    p[under] *= 0.88
    pitch[under] += 2.5
    truth[under] = "underperformance"

    # unplanned downtime: zero output with wind
    down = window("2025-05-14", "2025-05-17") | window("2025-10-02 06:00", "2025-10-02 20:00")
    down &= ws > 3.5
    p[down] = 0
    rpm[down] = 0
    pitch[down] = 88
    truth[down] = "downtime"

    # nacelle anemometer drift: reads 10% low in November (power looks too high for the speed)
    drift = window("2025-11-05", "2025-11-25") & (ws > 4)
    ws[drift] *= 0.9
    truth[drift] = "sensor_drift"

    df = pd.DataFrame({"wind_speed": ws.round(2), "power_kw": p.round(1), "pitch_deg": pitch.round(2),
                       "rotor_rpm": rpm.round(2), "truth": truth}, index=idx.rename("Timestamp"))
    df.to_csv(OUT / "sample_scada.csv")
    print(df["truth"].value_counts())


if __name__ == "__main__":
    main()
