"""The model that learns what a faulty reading looks like.

Gradient-boosted decision trees (scikit-learn), one model for anemometers and one for vanes. Input: the features in
features.py. Output: the probability that a reading is faulty. Examples come from two places:

- data/autoqc_training.npz: readings from made-up masts with planted faults. Ships with WindScope, holds no real data.
- real masts you teach it (learn.py): stored only on your own computer.

Training takes a few seconds, so the examples are stored rather than the trained model. The model then always matches
the installed scikit-learn version, and adding a mast means training again on everything.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from . import simulate
from .features import WD_FEATURES, WS_FEATURES, Mast

FEATURES = {"WS": WS_FEATURES, "WD": WD_FEATURES}
TRAINING = Path(__file__).resolve().parents[2] / "data" / "autoqc_training.npz"
REAL_WEIGHT = 0.5         # each real mast counts as much as half of all the made-up ones


def examples(data: pd.DataFrame, sensors: pd.DataFrame, truth: pd.DataFrame, limit: int | None = None, seed: int = 0) -> dict:
    """{kind: (features, truth)} for the readings whose truth is known (0 or 1). limit: most readings to take per kind."""
    rng = np.random.default_rng(seed)
    trusted = data.copy()
    if seed % 2:                          # half of the masts: neighbours already cleaned, as in the second pass of predict()
        for c in truth:
            trusted.loc[truth[c] == 1, c] = np.nan
    m, out = Mast(data, sensors, trusted), {}
    for kind, cols in (("WS", m.ws), ("WD", m.wd)):
        cols = [c for c in cols if c in truth]
        if not cols:
            continue
        X = np.concatenate([m.features(c).to_numpy() for c in cols])
        y = np.concatenate([truth[c].to_numpy() for c in cols])
        known = np.flatnonzero(y >= 0)
        if limit and len(known) > limit:
            known = rng.choice(known, limit, replace=False)
        out[kind] = (X[known], y[known].astype("int8"))
    return out


def simulated_examples(seed: int) -> dict:
    df, sensors, truth, _ = simulate.mast(seed)
    return examples(df, sensors, truth, limit=800, seed=seed)


def fit(real: list[dict] = (), training: Path = TRAINING) -> dict:
    """{kind: trained model}. real: examples() of the masts you taught it."""
    base, models = np.load(training), {}
    for kind in FEATURES:
        X, y = [base[f"{kind}_X"].astype("float32")], [base[f"{kind}_y"]]
        w = [np.ones(len(y[0]))]
        for r in real:
            if kind in r and len(r[kind][1]):
                X.append(r[kind][0])
                y.append(r[kind][1])
                w.append(np.full(len(y[-1]), REAL_WEIGHT * len(y[0]) / len(y[-1])))
        clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, max_leaf_nodes=24, min_samples_leaf=60,
                                             l2_regularization=1.0, early_stopping=False, random_state=0)
        models[kind] = clf.fit(np.concatenate(X), np.concatenate(y), sample_weight=np.concatenate(w))
    return models


@lru_cache(maxsize=1)
def base_model() -> dict:
    return fit()


def predict(data: pd.DataFrame, sensors: pd.DataFrame, models: dict | None = None) -> tuple[pd.DataFrame, Mast]:
    """(probability that each reading is faulty, the prepared mast).

    Two passes: the first finds the obvious faults, the second looks again with those readings taken out of the comparison.
    """
    models = models or base_model()
    p, trusted = None, data
    for _ in range(2):
        m = Mast(data, sensors, trusted)
        p = pd.DataFrame({c: models[c[:2]].predict_proba(m.features(c).to_numpy())[:, 1] for c in m.ws + m.wd}, index=data.index)
        p = p.where(data[p.columns].notna())
        trusted = data.copy()
        for c in p:
            trusted[c] = data[c].where(~(p[c] >= 0.9))
    return p, m
