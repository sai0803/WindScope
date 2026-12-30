"""How good is it in real wind? Two tests that never touch the training data.

    python -m windscope.autoqc.realtest my_cleaned_mast.txt      # plants faults in a mast you already cleaned
    python -m windscope.autoqc.realtest --public folder          # the public mast; writes docs/real_mast_test.json

1. Planted faults: take 120-day stretches of a cleaned real mast, damage them in known ways, validate, and compare. The wind is
   real, so are its odd nights and storms; only the faults are ours. The result includes what matters for a wind study: how far
   the mean speed is off before and after validation.
2. An engineer's flags: the public mast comes with the flags its engineer set, which the tool never saw.

The public mast is the demo data of brightwind (MIT licence, Copyright (c) 2024 Stephen Holleran). It is not copied into WindScope:
`pip download brightwind==2.8.0 --no-deps --no-binary :all:`, unpack it, and give the folder brightwind/demo_datasets.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from .. import io as wio
from .. import qc
from ..ingest import mast_file
from . import learn, simulate
from .evaluate import NAMES, _pct
from .validate import validate

OUT = Path(__file__).resolve().parents[2] / "docs" / "real_mast_test.json"
DAYS, STRETCHES = 120, range(100, 112)
SIZES = [(0, 12), (12, np.inf)]                                    # how far off a speed is, in %


def plant_and_validate(df: pd.DataFrame, sensors: pd.DataFrame, seed: int) -> dict:
    """One stretch. df must be clean: whatever is wrong in it counts as healthy."""
    rng = np.random.default_rng(seed)
    n = round(pd.Timedelta(days=DAYS) / (df.index[1] - df.index[0]))
    if len(df) > n:
        i = int(rng.integers(0, len(df) - n))
        df = df.iloc[i:i + n]
    bad, truth, planted = simulate.plant(df, sensors, rng)
    v = validate(bad, sensors)
    clean, rules = v.clean, qc.apply_flags(bad, qc.run_qc(bad, sensors=sensors))
    out = {"sensors": [], "faults": [], "sizes": []}
    for c in truth:
        t, asked = truth[c], pd.Series(False, index=bad.index)
        for p in v.doubtful:
            if p.channel == c:
                asked |= p.mask
        gone = bad[c].notna() & v._removed[c]
        row = {"kind": c[:2], "faulty": (t == 1).sum(), "healthy": (t == 0).sum(), "found": (gone & (t == 1)).sum(), "wrong": (gone & (t == 0)).sum(),
               "asked": (asked & (t == 1)).sum(), "rules": (bad[c].notna() & rules[c].isna() & (t == 1)).sum()}
        if c.startswith("WS"):                                     # mean of what is left, against the true speed at the same times
            off = lambda x: abs(x[c].mean() / df[c][x[c].notna()].mean() - 1) * 100 if x[c].notna().any() else np.nan
            row |= {"mean_off_raw": off(bad), "mean_off_rules": off(rules), "mean_off_auto": off(clean)}
        out["sensors"].append(row)
        for p in planted:
            if p["column"] != c:
                continue
            x = t.loc[p["start"]:p["end"]] == 1
            out["faults"].append({"kind": c[:2], "fault": p["fault"], "faulty": x.sum(), "found": (gone.loc[x.index] & x).sum(),
                                  "asked": (asked.loc[x.index] & x).sum()})
            if c.startswith("WS"):
                e = ((bad[c] / df[c] - 1).abs() * 100).loc[x.index].where(x & (df[c].loc[x.index] > 3))
                out["sizes"] += [{"from": a, "to": b, "faulty": ((e >= a) & (e < b)).sum(), "found": ((e >= a) & (e < b) & gone.loc[x.index]).sum()}
                                 for a, b in SIZES]
    return out


def _one(args):
    return plant_and_validate(*args)


def planted_faults(df: pd.DataFrame, sensors: pd.DataFrame, seeds=STRETCHES) -> dict:
    s = sensors[sensors["kind"].isin(["WS", "WD"]) & sensors["column"].isin(df.columns)]
    df = df[[c for c in df if c.removesuffix("_SD") in set(s["column"])]]
    os.environ["OMP_NUM_THREADS"] = "1"
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as ex:
        parts = list(ex.map(_one, [(df, s, k) for k in seeds]))
    t = {k: pd.DataFrame([r for p in parts for r in p[k]]) for k in ("sensors", "faults", "sizes")}
    res = {"stretches": len(seeds), "days_each": DAYS, "sensors": {}, "faults": []}
    for kind, name in (("WS", "Anemometers"), ("WD", "Vanes")):
        g = t["sensors"][t["sensors"]["kind"] == kind].sum(numeric_only=True)
        if len(g) and g["faulty"]:
            res["sensors"][name] = {"rules_found_pct": _pct(g["rules"], g["faulty"]), "auto_found_pct": _pct(g["found"], g["faulty"]),
                                    "asked_pct": _pct(g["asked"], g["faulty"]), "auto_healthy_removed_pct": _pct(g["wrong"], g["healthy"], 2)}
    for (kind, fault), g in t["faults"].groupby(["kind", "fault"]):
        g = g.sum(numeric_only=True)
        res["faults"].append({"fault": NAMES[fault] + (" (vane)" if (kind, fault) == ("WD", "stuck") else ""), "faulty_readings": int(g["faulty"]),
                              "auto_found_pct": _pct(g["found"], g["faulty"]), "asked_pct": _pct(g["asked"], g["faulty"])})
    z = t["sizes"].groupby("from").sum(numeric_only=True)
    res["speeds_off_by_under_12_pct_found"], res["speeds_off_by_12_pct_or_more_found"] = (_pct(z["found"][a], z["faulty"][a]) for a, _ in SIZES)
    hit = t["sensors"][(t["sensors"]["kind"] == "WS") & (t["sensors"]["faulty"] > 0)]
    res["mean_speed_error_pct"] = {k: round(float(hit[f"mean_off_{k}"].mean()), 2) for k in ("raw", "rules", "auto")}
    return res


def public_mast(folder: str):
    """(raw, sensors, truth): truth is 1 where the engineer flagged the reading, 0 where not, -1 where there is none."""
    m = mast_file.read(Path(folder) / "windographer_demo_data.txt")
    s, raw = m.sensor_table(), wio.regularise(m.data)
    flags = pd.read_csv(Path(folder) / "windographer_flagging_log.txt", sep="\t")
    s = s[s["kind"].isin(["WS", "WD"]) & s["column"].notna()]
    truth = pd.DataFrame(0, index=raw.index, columns=list(s["column"]))
    where = dict(zip(s["source"], s["column"]))
    for r in flags.itertuples(index=False):
        if r[0] in where:
            truth.loc[(raw.index >= pd.Timestamp(r[2])) & (raw.index < pd.Timestamp(r[3])), where[r[0]]] = 1
    return raw, s, truth.where(raw[truth.columns].notna(), -1)


def main(args: list[str]) -> dict:
    if args[0] != "--public":
        m = mast_file.read(args[0])
        return {"planted_faults": planted_faults(wio.regularise(m.data), m.sensor_table())}
    raw, s, truth = public_mast(args[1])
    v = validate(raw, s)
    score = lambda x: {k: float(n) for k, n in learn.score(x, truth).items()}
    healthy = raw.copy()
    for c in truth:
        healthy.loc[truth[c] == 1, c] = np.nan
    res = {"mast": "brightwind demo mast", "engineer_flags": {"rules": score(learn.rules_only(raw, s)), "auto": score(raw.notna() & v.clean.isna())},
           # the vanes fail one after another from December 2016, so the planted faults use the time before
           "planted_faults": planted_faults(healthy.loc[:"2016-12-20"], s)}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    return res


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    print(json.dumps(main(sys.argv[1:]), indent=1))
