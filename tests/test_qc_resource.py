import numpy as np
import pandas as pd
import pytest
from windscope import io, qc, resource


@pytest.fixture(scope="module")
def mast(root):
    raw = io.regularise(io.load_csv(root / "data" / "sample_mast.csv"))
    flags = qc.run_qc(raw)
    return raw, flags, qc.apply_flags(raw, flags)


def test_regular_index(mast):
    raw, _, _ = mast
    assert (raw.index.to_series().diff().dropna() == pd.Timedelta("10min")).all()


def test_injected_faults_are_caught(mast):
    raw, flags, clean = mast
    ws = raw.loc["2025-02-10":"2025-02-12", "WS_100"].notna()
    assert flags.loc["2025-02-10":"2025-02-12", "WS_100|flatline"][ws].all()
    wd = raw.loc["2025-03-05":"2025-03-07", "WD_118"].notna()
    assert flags.loc["2025-03-05":"2025-03-07", "WD_118|flatline"][wd].all()
    assert clean["WS_80"].max() < 40
    assert clean["T_115"].min() > -10
    assert clean.loc["2025-07-03 06:00":"2025-07-03 18:00", "WS_120"].isna().mean() > 0.5


def test_flatline_ignores_short_runs():
    s = pd.Series([5.0, 5.0, 5.0, 6.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 8.0])
    f = qc.flag_flatline(s, n=6)
    assert f.tolist() == [False] * 4 + [True] * 6 + [False]


def test_spike_detects_out_and_back():
    s = pd.Series(np.sin(np.linspace(0, 6, 200)) * 2 + 8)
    s.iloc[100] = 30
    f = qc.flag_spike(s, 6)
    assert f.iloc[100] and f.sum() == 1


def test_sector_assignment():
    wd = pd.Series([0, 14.9, 15, 344.9, 345, 250])
    assert resource.sector_of(wd, 12).tolist() == [0, 0, 1, 11, 0, 8]


def test_rose_sums_to_100(mast):
    _, _, clean = mast
    assert resource.wind_rose(clean.WS_120, clean.WD_118).values.sum() == pytest.approx(100)


def test_momm_equals_mean_for_uniform_data():
    idx = pd.date_range("2025-01-01", "2025-12-31 23:50", freq="10min")
    s = pd.Series(7.0, index=idx)
    assert resource.long_term_mean_of_monthly_means(s) == pytest.approx(7.0)
