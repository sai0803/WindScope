"""Automatic validation: planted faults are found, healthy data is left alone, and it learns from a cleaned file."""
import json

import numpy as np
import pandas as pd
import pytest

from windscope import io as wio
from windscope.autoqc import learn, model, realtest, review, simulate
from windscope.autoqc.features import usual_turn
from windscope.autoqc.validate import validate
from windscope.ingest import mast_file


@pytest.fixture(scope="module")
def mast():
    """A healthy mast with four anemometers and two vanes, not among the training masts."""
    for seed in range(5000, 5100):
        df, s = simulate.healthy(np.random.default_rng(seed), days=90)
        if (s["kind"] == "WS").sum() >= 4 and (s["kind"] == "WD").sum() == 2:
            return df, s
    raise AssertionError


def damaged(mast, how):
    df, s = mast
    df = df.copy()
    how(df, s)
    return df, s


def test_healthy_mast_is_left_alone(mast):
    df, s = mast
    v = validate(df, s)
    lost = (df.notna() & v.clean.isna()).to_numpy().sum() / df.notna().to_numpy().sum()
    assert lost < 0.005


def test_cup_that_reads_low_is_found_and_neighbours_kept(mast):
    span = slice(4000, 7000)

    def low(df, s):
        c = df.columns.get_loc(s["column"][0])
        df.iloc[span, c] = df.iloc[span, c] * 0.75
    df, s = damaged(mast, low)
    v = validate(df, s)
    lost = df.notna() & v.clean.isna()
    windy = df[s["column"][2]] > 4
    top = lost[s["column"][0]].iloc[span][windy.iloc[span]]
    assert top.mean() > 0.95
    others = [c for c in s["column"][1:] if c.startswith("WS_")]
    assert lost[others].iloc[span].to_numpy().mean() < 0.02
    p = max((p for p in v.periods if p.channel == s["column"][0]), key=lambda p: p.hours)
    assert p.cause == "low" and -28 < p.evidence["error_vs_other_sensors_pct"] < -20
    assert "below" in p.reason


def test_deviation_goes_with_its_mean(mast):
    df, s = damaged(mast, lambda df, s: df.iloc.__setitem__((slice(1000, 1500), df.columns.get_loc(s["column"][0])), s["offset"][0]))
    c = s["column"][0]
    v = validate(df, s)
    if c + "_SD" in df:
        assert v.clean[c + "_SD"].iloc[1000:1500].isna().mean() > 0.9


def _turned(mast, by, keep_speeds):
    wd = [c for c in mast[1]["column"] if c.startswith("WD_")]

    def twist(df, s):
        df.iloc[5000:9000, df.columns.get_loc(wd[1])] = (df[wd[1]].iloc[5000:9000] + by) % 360
    df, s = damaged(mast, twist)
    ws = [c for c in s["column"] if c.startswith("WS_")][:keep_speeds]
    s = s[s["column"].isin(ws + wd)]
    return validate(df[[c for c in df if c.removesuffix("_SD") in set(s["column"])]], s), wd


def test_anemometers_show_which_vane_turned(mast):
    v, wd = _turned(mast, 60, 9)
    lost = (v.raw.notna() & v.clean.isna()).iloc[5000:9000]
    assert lost[wd[1]].mean() > 0.9 and lost[wd[0]].mean() < 0.05
    assert any("agree with the other vane" in p.reason for p in v.periods)


def test_half_turn_is_noticed(mast):
    """The turned vane points where the wind never blew before, so the anemometers cannot settle it and it has to ask."""
    v, _ = _turned(mast, 180, 9)
    assert any(p.cause == "direction" and p.hours > 300 and p.doubtful for p in v.periods)


def test_turned_vane_is_a_question_when_nothing_shows_which(mast):
    v, _ = _turned(mast, 60, 1)
    q = [p for p in v.doubtful if p.cause == "direction"]
    assert len(q) == 1 and q[0].hours > 300
    before = v.clean[q[0].channel].notna().sum()
    v.decide(q[0].id, not q[0].remove)
    assert v.clean[q[0].channel].notna().sum() != before
    assert v.log()["decided_by"].eq("you").any()


def test_median_of_angles_near_180():
    t = pd.date_range("2024", periods=300, freq="10min")
    d = pd.Series(np.where(np.arange(300) % 2, 178.0, -178.0), index=t)
    assert (usual_turn(d, pd.Timedelta("1D")).abs() > 177).all()


def test_faults_planted_in_a_given_mast(mast):
    df, s = mast
    r = realtest.plant_and_validate(df, s, 3)
    x = pd.DataFrame(r["sensors"])
    assert x["faulty"].sum() > 0 and x["found"].sum() / x["faulty"].sum() > 0.6
    assert x["mean_off_auto"].mean() < x["mean_off_raw"].mean()


# ---------------------------------------------------------------- review by a language model

class Reply:
    """Stands in for Groq."""
    def __init__(self, make):
        self.make, self.sent = make, []

    def ask(self, prompt):
        part = json.loads(prompt.split("Periods:\n")[1])
        self.sent += part
        return self.make([p["id"] for p in part])


@pytest.fixture
def doubtful(mast):
    c = mast[1]["column"][0]

    def fail(df, s):                                               # on and off: 6 h dead, 6 h fine, for four weeks
        i = np.arange(4000, 8000)
        df.iloc[i[(i // 36) % 2 == 0], df.columns.get_loc(c)] = s["offset"][0]
    df, s = damaged(mast, fail)
    v = validate(df, s)
    assert v.doubtful
    return v


def test_ai_answer_is_applied(doubtful):
    n = len(doubtful.doubtful)
    r = review.review(doubtful, Reply(lambda ids: "Here:\n" + json.dumps(
        [{"id": i, "decision": "keep", "reason": "It matches the other sensors."} for i in ids])))
    assert r == {"decided": n, "left": 0}
    assert all(p.decided_by == "AI" and not p.remove for p in doubtful.doubtful)


@pytest.mark.parametrize("answer", ["no idea", "[{]", '[{"id": 1, "decision": "remove", "reason": "It is 87.3 % off."}]',
                                    '[{"id": 1, "decision": "delete everything", "reason": "x"}]', '[{"id": 99, "decision": "keep", "reason": "x"}]',
                                    '[{"id": 1, "decision": "unsure", "reason": "Weak evidence."}]'])
def test_bad_ai_answer_changes_nothing(doubtful, answer):
    before = [(p.remove, p.decided_by) for p in doubtful.doubtful]
    assert review.review(doubtful, Reply(lambda ids: answer))["decided"] == 0
    assert [(p.remove, p.decided_by) for p in doubtful.doubtful] == before


def test_many_periods_go_in_small_batches(doubtful, monkeypatch):
    monkeypatch.setattr(review, "payload", lambda v: [{"id": i} for i in range(review.BATCH * 2 + 1)])
    sizes = []
    r = review.review(doubtful, Reply(lambda ids: sizes.append(len(ids)) or "[]"))
    assert sizes == [review.BATCH, review.BATCH, 1] and r == {"decided": 0, "left": review.BATCH * 2 + 1}


def test_no_names_dates_or_places_are_sent(doubtful):
    c = Reply(lambda ids: "[]")
    review.review(doubtful, c)
    sent = json.dumps(c.sent)
    assert not any(x in sent for x in doubtful.raw.columns) and str(doubtful.raw.index[0].year) not in sent


# ---------------------------------------------------------------- learning from a cleaned file

def _export(df, s):
    s = s.assign(channel=range(1, len(s) + 1))
    return mast_file.MastExport({"name": "x"}, s, df, pd.DataFrame(index=df.index))


@pytest.fixture(scope="module")
def pair():
    df, s, truth, _ = simulate.mast(6001)
    cols = list(truth.columns)
    clean = df[cols].where(truth != 1).round(2)
    clean.columns = [f"Signal {i}" for i in range(len(cols))]      # WindPRO uses its own names
    return df, s, truth, clean


def test_labels_from_a_cleaned_file(pair):
    df, s, truth, clean = pair
    got, cols, _ = learn.labels(wio.regularise(df), clean)
    for i, c in enumerate(truth):
        if c in cols:
            assert cols[c] == f"Signal {i}"
            known = truth[c] != -1
            assert (got[c][known] == truth[c][known]).mean() > 0.999


def test_time_zone_difference_is_found(pair):
    df, _, truth, clean = pair
    moved = clean.copy()
    moved.index = moved.index - pd.Timedelta("5h30min")
    got, cols, notes = learn.labels(df, moved)
    assert cols and "5.5 h" in notes[0]


def test_wrong_pair_is_refused(pair):
    df, _, _, clean = pair
    other = simulate.mast(6002)[0]
    other.index = pd.date_range(df.index[0], periods=len(other), freq="10min")
    with pytest.raises(learn.PairError, match="do not match"):
        learn.labels(df, other)
    with pytest.raises(learn.PairError, match="Nothing was removed"):
        learn.labels(df, df)


def test_learning_is_scored_before_it_is_used(pair, tmp_path):
    df, s, _, clean = pair
    lib = learn.Library(tmp_path)
    r = lib.add("My site / 1", _export(df, s), clean)
    assert r["found_pct"] > r["rules_found_pct"] and r["learned_from_before"] == 0
    assert lib.names() == ["My_site_1"] and len(lib.examples()) == 1 and lib.examples(without="My_site_1") == []
    assert set(lib.models()) == {"WS", "WD"}
    z = np.load(tmp_path / "My_site_1.npz")
    assert set(z.files) == {"WS_X", "WS_y", "WD_X", "WD_y"}         # numbers for the model only
    lib.remove("My_site_1")
    assert lib.names() == [] and lib.scores().empty


def test_training_file_matches_the_features():
    z = np.load(model.TRAINING)
    assert all(z[f"{k}_X"].shape[1] == len(f) for k, f in model.FEATURES.items())
