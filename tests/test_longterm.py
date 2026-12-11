import numpy as np
import pandas as pd
import pytest
from windscope import longterm, aep, powercurve as pcm


def test_variance_ratio_recovers_linear_relation():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2010-01-01", periods=50_000, freq="h")
    ref = pd.DataFrame({"ws": rng.weibull(2, len(idx)) * 7, "wd": rng.uniform(0, 360, len(idx))}, index=idx)
    site = 0.5 + 1.2 * ref["ws"]
    conc = longterm.concurrent(site, ref, "ws", "wd", freq="1h")
    fits = longterm.fit(conc)
    pred = longterm.predict(ref, "ws", "wd", fits)
    np.testing.assert_allclose(pred.values, site.values, rtol=1e-9)


def test_variance_ratio_preserves_variance():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2010-01-01", periods=20_000, freq="h")
    ref = pd.DataFrame({"ws": rng.weibull(2, len(idx)) * 7, "wd": 90.0}, index=idx)
    site = 1.1 * ref["ws"] + rng.normal(0, 1.0, len(idx))
    conc = longterm.concurrent(site, ref, "ws", "wd")
    pred = longterm.predict(ref, "ws", "wd", longterm.fit(conc))
    assert pred.std() == pytest.approx(site.std(), rel=0.01)


def test_calendar_weighted_equals_plain_for_one_full_year():
    idx = pd.date_range("2025-01-01", "2025-12-31 23:00", freq="h")
    v = pd.Series(np.where(idx.month.isin([6, 7, 8]), 10.0, 6.0), index=idx)
    pc = pcm.PowerCurve("t", [0, 3, 12, 25, 25.01], [0, 0, 3000, 3000, 0])
    a = aep.gross_aep_calendar_weighted(v, pc)["aep_mwh"]
    b = aep.gross_aep_timeseries(v, pc)["aep_mwh"]
    assert a == pytest.approx(b, rel=0.005)
