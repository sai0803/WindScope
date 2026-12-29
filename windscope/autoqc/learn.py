"""Learn from masts an engineer has already cleaned.

Give the raw file and the cleaned file of one mast. Every reading that is in the raw file but missing from the cleaned one
was judged bad; every reading that is still there was judged good. That gives the model real examples with real answers.

The examples stay on this computer, in a folder outside the program (~/.windscope/masts), so they cannot end up on GitHub.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .. import io as wio, qc
from ..ingest import mast_file
from . import model
from .features import turn
from .validate import validate

FOLDER = Path.home() / ".windscope" / "masts"
MAX_EXAMPLES = 60000                          # per mast and sensor type, so that one long record does not dominate
SAME = {"WS": 0.06, "WD": 1.1}                # rounding differences between two exports


class PairError(ValueError):
    pass


def _fits(raw: pd.Series, clean: pd.Series, kind: str) -> tuple[float, float]:
    """(share of the cleaned readings that equal the raw ones, share of raw readings still present)."""
    both = pd.concat([raw, clean], axis=1, keys=["r", "c"]).dropna()
    if len(both) < 300:
        return 0.0, 0.0
    d = turn(both["r"], both["c"]) if kind == "WD" else both["r"] - both["c"]
    return float((d.abs() <= SAME[kind]).mean()), len(both) / max(raw.notna().sum(), 1)


def match_columns(raw: pd.DataFrame, clean: pd.DataFrame) -> dict:
    """{raw column: cleaned column}. Matched by the readings themselves, because WindPRO renames the columns."""
    out, taken = {}, set()
    scores = []
    for r in raw.columns:
        if r[:3] in ("WS_", "WD_") and not r.endswith("_SD"):
            for c in clean.columns:
                same, kept = _fits(raw[r], clean[c], r[:2])
                if same > 0.9:
                    scores.append((same, kept, r, c))
    for same, kept, r, c in sorted(scores, reverse=True):
        if r not in out and c not in taken:
            out[r] = c
            taken.add(c)
    return out


def labels(raw: pd.DataFrame, clean: pd.DataFrame) -> tuple[pd.DataFrame, dict, list[str]]:
    """(truth, matched columns, notes). truth: 1 the engineer removed it, 0 kept it, -1 not known."""
    notes, clean = [], clean[~clean.index.duplicated()]
    for shift in (0, *[s * h for h in (0.5, 1, 5.5, 6, 0.1667) for s in (1, -1)]):         # exports may differ in time zone
        moved = clean.copy()
        moved.index = (clean.index + pd.Timedelta(hours=shift)).round("1min")
        moved = moved.reindex(raw.index)
        cols = match_columns(raw, moved)
        if cols:
            break
    else:
        raise PairError("The readings in the two files do not match. Check that both are from the same mast, cover the same months, and "
                        "that the cleaned file holds measured values (not corrected, averaged or gap-filled ones).")
    if shift:
        notes.append(f"The cleaned file was moved by {shift:g} h to line up with the raw file.")
    truth = pd.DataFrame(-1, index=raw.index, columns=list(cols), dtype=int)
    a, b = clean.index.min() + pd.Timedelta(hours=shift), clean.index.max() + pd.Timedelta(hours=shift)
    inside = (raw.index >= a) & (raw.index <= b)          # outside the cleaned file's period nothing was judged
    for r, c in cols.items():
        d = (turn(raw[r], moved[c]) if r.startswith("WD_") else raw[r] - moved[c]).abs()
        gone = moved[c].isna() | (moved[c] < -1) | (moved[c] > 400)
        truth.loc[inside & raw[r].notna() & gone, r] = 1
        truth.loc[inside & (d <= SAME[r[:2]]), r] = 0
    missed = [c for c in raw if c[:3] in ("WS_", "WD_") and not c.endswith("_SD") and c not in cols]
    if missed:
        notes.append("Not found in the cleaned file, so not used: " + ", ".join(missed) + ".")
    if not (truth == 1).any().any():
        raise PairError("Nothing was removed in the cleaned file. Export it from WindPRO with the disabled readings left out.")
    return truth, cols, notes


def score(removed: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """How well automatic removal agrees with the engineer, over all matched sensors."""
    bad, good, r = (truth == 1).to_numpy(), (truth == 0).to_numpy(), removed[truth.columns].to_numpy()
    pct = lambda a, b: round(100 * a / b, 1) if b else None
    return {"engineer_removed": int(bad.sum()), "found_pct": pct((r & bad).sum(), bad.sum()),
            "good_removed_pct": pct((r & good).sum(), good.sum()), "agree_pct": pct((r & bad).sum() + (~r & good).sum(), bad.sum() + good.sum())}


def removed_by(raw, sensors, models=None) -> pd.DataFrame:
    """What automatic validation removes when nobody touches the doubtful periods."""
    v = validate(raw, sensors, models)
    clean = v.clean
    return raw.notna() & clean.isna()


def rules_only(raw, sensors) -> pd.DataFrame:
    return raw.notna() & qc.apply_flags(raw, qc.run_qc(raw, sensors=sensors)).isna()


class Library:
    """The masts taught so far. One file per mast with features and answers; no dates, names or coordinates inside."""

    def __init__(self, folder: Path | None = None):
        self.folder = Path(folder or FOLDER)

    def names(self) -> list[str]:
        return sorted(p.stem for p in self.folder.glob("*.npz"))

    def examples(self, without: str | None = None) -> list[dict]:
        out = []
        for n in self.names():
            if n != without:
                z = np.load(self.folder / f"{n}.npz")
                if all(z[f"{k}_X"].shape[1] == len(model.FEATURES[k]) for k in model.FEATURES if f"{k}_X" in z):
                    out.append({k: (z[f"{k}_X"], z[f"{k}_y"]) for k in model.FEATURES if f"{k}_X" in z})
        return out

    def models(self, without: str | None = None) -> dict:
        real = self.examples(without)
        return model.fit(real) if real else model.base_model()

    def scores(self) -> pd.DataFrame:
        rows = [json.loads(p.read_text()) for p in sorted(self.folder.glob("*.json"))]
        return pd.DataFrame(rows)

    def add(self, name: str, export: mast_file.MastExport, cleaned) -> dict:
        """Score the mast first with a model that has not seen it, then learn from it."""
        name = re.sub(r"[^\w-]+", "_", name).strip("_") or "mast"
        raw = wio.regularise(export.data)
        clean = mast_file.read_columns(cleaned) if not isinstance(cleaned, pd.DataFrame) else cleaned
        sensors = export.sensor_table()
        truth, cols, notes = labels(raw, clean)
        others = [n for n in self.names() if n != name]
        res = {"mast": name, "sensors": len(cols), "learned_from_before": len(others),
               **{f"rules_{k}": v for k, v in score(rules_only(raw, sensors), truth).items() if k != "engineer_removed"},
               **score(removed_by(raw, sensors, self.models(without=name)), truth)}
        ex = model.examples(raw, sensors, truth, limit=MAX_EXAMPLES, seed=1)
        self.folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.folder / f"{name}.npz", **{f"{k}_{x}": a for k, (X, y) in ex.items() for x, a in (("X", X), ("y", y))})
        (self.folder / f"{name}.json").write_text(json.dumps(res))
        return {**res, "notes": notes, "matched": cols}

    def remove(self, name: str):
        for ext in ("npz", "json"):
            (self.folder / f"{name}.{ext}").unlink(missing_ok=True)
