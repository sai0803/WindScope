"""How good is it? Measured on made-up masts that were never used for training.

    python -m windscope.autoqc.evaluate        # about 1 minute; writes docs/auto_validation.json

These numbers are for planted faults. How well it does on real masts can only be measured with masts an engineer has
cleaned (learn.py).
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pandas as pd

from .. import qc
from . import simulate
from .validate import validate

OUT = Path(__file__).resolve().parents[2] / "docs" / "auto_validation.json"
TEST_SEEDS = range(2000, 2040)                 # training uses 0 to 239, the limits in validate.py were chosen on 1000 to 1031
NAMES = {"dead": "Dead sensor", "stuck": "Stuck on one value", "intermittent": "Signal comes and goes", "slowing": "Cup slows down over weeks",
         "step": "Sudden change in calibration", "erratic": "Erratic readings", "spikes": "Single spikes",
         "vane_turned": "Vane turned on its boom", "vane_erratic": "Vane jumps about"}


def _count(removed, truth):
    bad, good = truth == 1, truth == 0
    return {"faulty": int(bad.sum()), "found": int((removed & bad).sum()), "healthy": int(good.sum()), "wrong": int((removed & good).sum())}


def one(seed: int) -> list[dict]:
    df, sensors, truth, planted = simulate.mast(seed)
    v = validate(df, sensors)
    rules = qc.run_qc(df, sensors=sensors)
    rows = []
    for c in truth:
        t = truth[c]
        old = rules[[k for k in rules if k.split("|")[0] == c and not k.endswith("|missing")]].any(axis=1)
        asked = pd.Series(False, index=df.index)
        for p in v.doubtful:
            if p.channel == c:
                asked |= p.mask
        spans = [("all", t.index[0], t.index[-1])] + [(p["fault"], p["start"], p["end"]) for p in planted if p["column"] == c]
        for fault, a, b in spans:
            x = t.loc[a:b]
            r = {"seed": seed, "kind": c[:2], "fault": fault, "asked": int((asked.loc[a:b] & (x == 1)).sum()), "questions": 0}
            if fault == "all":
                r["questions"] = sum(p.channel == c for p in v.doubtful)
            r |= {f"auto_{k}": n for k, n in _count(v._removed[c].loc[a:b], x).items()}
            r |= {f"rules_{k}": n for k, n in _count(old.loc[a:b], x).items()}
            rows.append(r)
    return rows


def _pct(a, b, d=1):
    return round(100 * a / b, d) if b else None


def summary(rows: pd.DataFrame, masts: int) -> dict:
    out = {"masts": masts, "questions_per_mast": round(rows["questions"].sum() / masts, 1), "sensors": {}, "faults": []}
    for kind, name in (("WS", "Anemometers"), ("WD", "Vanes")):
        s = rows[(rows["fault"] == "all") & (rows["kind"] == kind)].sum(numeric_only=True)
        out["sensors"][name] = {
            **{f"{k}_found_pct": _pct(s[f"{k}_found"], s["auto_faulty"]) for k in ("rules", "auto")},
            "asked_pct": _pct(s["asked"], s["auto_faulty"]),
            **{f"{k}_healthy_removed_pct": _pct(s[f"{k}_wrong"], s["auto_healthy"], 2) for k in ("rules", "auto")},
            "auto_removed_that_was_faulty_pct": _pct(s["auto_found"], s["auto_found"] + s["auto_wrong"])}
    for fault, g in rows[rows["fault"] != "all"].groupby("fault"):
        for kind, k in g.groupby("kind"):
            s = k.sum(numeric_only=True)
            label = NAMES[fault] + (" (vane)" if fault == "stuck" and kind == "WD" else "")
            out["faults"].append({"fault": label, "faulty_readings": int(s["auto_faulty"]), "rules_found_pct": _pct(s["rules_found"], s["auto_faulty"]),
                                  "auto_found_pct": _pct(s["auto_found"], s["auto_faulty"]), "asked_pct": _pct(s["asked"], s["auto_faulty"])})
    return out


if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = "1"                    # one mast per processor; fresh processes, so that they see this
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as ex:
        rows = pd.DataFrame([r for part in ex.map(one, TEST_SEEDS) for r in part])
    res = summary(rows, len(TEST_SEEDS))
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(pd.DataFrame(res["sensors"]).to_string())
    print(pd.DataFrame(res["faults"]).to_string(index=False))
    print("questions per mast", res["questions_per_mast"])
