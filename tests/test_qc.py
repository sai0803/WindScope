import numpy as np
import pandas as pd
import pytest
from windscope import io, qc
from windscope.ingest import mast_file


@pytest.fixture(scope="module")
def mast(root):
    df = mast_file.read(root / "data" / "sample_symphonie_export.txt").data
    raw = io.regularise(df.drop(columns="WS_120_SSE").rename(columns={"WS_120_NNW": "WS_120"}))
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
