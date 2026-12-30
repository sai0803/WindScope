import numpy as np
import pandas as pd
import pytest

from windscope import io as wio, qc
from windscope.ingest import mast_file, merge
from windscope.export import windpro


@pytest.fixture(scope="module")
def mast(root):
    return mast_file.read(root / "data" / "sample_symphonie_export.txt")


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


def test_timeseries_export_blanks_flagged_values():
    idx = pd.date_range("2025-01-01", periods=2, freq="10min")
    txt = windpro.timeseries_txt(pd.DataFrame({"WS_120": [5.0, np.nan]}, index=idx))
    assert txt.splitlines()[2] == "2025-01-01 00:10\t"


def test_flag_log_periods(mast):
    raw = wio.regularise(mast.data)
    log = qc.flag_log(qc.run_qc(raw, sensors=mast.sensor_table()), min_records=6)
    dead = log[(log["channel"] == "WS_120_SSE") & (log["check"] == "offset")]
    assert dead["hours"].max() > 100
