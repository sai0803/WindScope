import io
import json

import numpy as np
import pandas as pd
import pytest

from windscope import io as wio, qc
from windscope.ingest import symphonie, merge, reference
from windscope.export import windpro


@pytest.fixture(scope="module")
def mast(root):
    return symphonie.read(root / "data" / "sample_symphonie_export.txt")


def test_header_gives_sensor_config(mast):
    st = mast.sensor_table().set_index("channel")
    assert st.loc[1, "height_m"] == 120 and st.loc[1, "bearing_deg"] == 330
    assert st.loc[2, "column"] == "WS_120_SSE" and st.loc[3, "column"] == "WS_100"
    assert st.loc[16, "kind"] == "T" and st.loc[17, "kind"] == "P"
    assert mast.site["time_zone"] == "UTC+5:30" and mast.site["latitude"] == pytest.approx(11.2)


def test_dead_boom_and_dead_barometer_flagged(mast):
    raw = wio.regularise(mast.data)
    f = qc.run_qc(raw, sensors=mast.sensor_table())
    assert f.loc["2025-06-03":"2025-06-10", "WS_120_SSE|offset"].mean() > 0.95
    assert f.loc["2025-03-11":"2025-03-15", "P_110|offset"].all()
    assert f["WS_120_NNW|offset"].sum() == 0


def test_calm_is_not_a_dead_sensor():
    idx = pd.date_range("2025-01-01", periods=6, freq="10min")
    df = pd.DataFrame({"WS_100": [0.23, 0.23, 5, 6, 0.23, 7], "WS_80": [0.22, 0.22, 4, 5, 4.5, 6]}, index=idx)
    st = pd.DataFrame({"column": ["WS_100", "WS_80"], "offset": [0.23, 0.22]})
    f = qc.run_qc(df, sensors=st)
    assert f["WS_100|offset"].tolist() == [False, False, False, False, True, False]


def test_merge_avoids_mast_shadow():
    idx = pd.date_range("2025-01-01", periods=4, freq="10min")
    wd = pd.Series([150.0, 330.0, 60.0, 150.0], index=idx)       # 150 deg wind shadows the 330 boom
    a = pd.Series([8.8, 10.0, 10.0, np.nan], index=idx)            # boom 330
    b = pd.Series([10.0, 8.8, 10.2, 10.0], index=idx)              # boom 150
    out, src = merge.merge_pair(a, b, 330, 150, wd)
    assert src.tolist() == ["b", "a", "mean", "b"]
    assert out.tolist() == [10.0, 10.0, 10.1, 10.0]


def test_merged_series_removes_shadow_bias(mast):
    raw = wio.regularise(mast.data)
    clean = qc.apply_flags(raw, qc.run_qc(raw, sensors=mast.sensor_table()))
    m, rep = merge.merge_redundant(clean, mast.sensor_table())
    assert m["WS_120"].mean() > max(clean["WS_120_NNW"].mean(), clean["WS_120_SSE"].mean())
    assert rep["WS_120"]["ratio_b_over_a_clear"] == pytest.approx(1.0, abs=0.01)


def test_era5_nodes_and_utc():
    nodes = reference.era5_grid_nodes(11.02, 78.61)
    assert (11.0, 78.5) in nodes and (11.0, 78.75) in nodes and len(nodes) == 4
    idx = pd.DatetimeIndex(["2025-01-01 05:30"])
    assert reference.to_utc(idx, "UTC+5:30")[0] == pd.Timestamp("2025-01-01 00:00")


def test_screening_finds_time_shift(root):
    ref = wio.load_csv(root / "data" / "sample_reference.csv").loc["2024-10":"2025-12"]
    site = (ref["WS_100"] * 1.1).resample("10min").ffill()
    shifted = site.copy()
    shifted.index = shifted.index + pd.Timedelta("5h30min")     # local time, not converted
    t = reference.screen(shifted, {"node": ref})
    assert t.loc["node", "best_lag_h"] in (5, 6)
    assert reference.lag_warning(t)
    t2 = reference.screen(site, {"node": ref})
    assert t2.loc["node", "best_lag_h"] == 0 and t2.loc["node", "r2_hourly"] > 0.99


def test_open_meteo_parser_with_fake_response():
    payload = {"hourly": {"time": ["2025-01-01T00:00", "2025-01-01T01:00"], "wind_speed_100m": [5.0, 6.0],
                          "wind_direction_100m": [250, 260], "temperature_2m": [24.0, 23.5]}}

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    seen = {}

    def opener(url, timeout):
        seen["url"] = url
        return Resp(json.dumps(payload).encode())

    df = reference.fetch_open_meteo(11.0, 78.5, "2025-01-01", "2025-01-01", opener=opener)
    assert df["WS_100"].tolist() == [5.0, 6.0] and "models=era5" in seen["url"]


def test_wasp_tab_roundtrip():
    rng = np.random.default_rng(0)
    ws = pd.Series(rng.weibull(2, 5000) * 7)
    wd = pd.Series(rng.uniform(0, 360, 5000))
    t = windpro.read_wasp_tab(windpro.wasp_tab(ws, wd, 11.2, 77.9, 120, "demo"))
    assert t["sectors"] == 12 and sum(t["freq"]) == pytest.approx(100, abs=0.1)
    assert np.allclose(t["table"].sum(axis=0), 1000, atol=0.5)


def test_timeseries_export_blanks_flagged_values():
    idx = pd.date_range("2025-01-01", periods=2, freq="10min")
    txt = windpro.timeseries_txt(pd.DataFrame({"WS_120": [5.0, np.nan]}, index=idx))
    assert txt.splitlines()[2] == "2025-01-01 00:10\t"


def test_flag_log_periods(mast):
    raw = wio.regularise(mast.data)
    log = qc.flag_log(qc.run_qc(raw, sensors=mast.sensor_table()), min_records=6)
    dead = log[(log["channel"] == "WS_120_SSE") & (log["check"] == "offset")]
    assert dead["hours"].max() > 100
