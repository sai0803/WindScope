"""Read a power curve table (wind speed, power, ct) for the Power Curve sheet of the EYA Excel."""
from __future__ import annotations

import io
import re

import pandas as pd

from .ingest.mast_file import _bytes, decode


def curve_table(source) -> pd.DataFrame:
    """Columns ws (m/s), power_kw and, when present, ct."""
    b, name = _bytes(source)
    if b[:4] in (b"PK\x03\x04", b"\xd0\xcf\x11\xe0"):
        sheets = pd.read_excel(io.BytesIO(b), header=None, sheet_name=None)
        order = sorted(sheets, key=lambda n: "power" not in str(n).lower())        # a 'Power Curve' sheet first
        grids = [sheets[n].astype(object).where(sheets[n].notna(), "").astype(str).values.tolist() for n in order]
    else:
        lines = [l for l in decode(b).splitlines() if l.strip()]
        sep = max("\t;,", key=lambda s: sum(s in l for l in lines))
        grids = [[l.split(sep) for l in lines]]
    for rows in grids:
        for i, r in enumerate(rows[:40]):
            names = [str(c).strip().strip('"').lower() for c in r]
            w = next((j for j, c in enumerate(names) if re.match(r"(ws|wind|speed|v\b|v[ _\[(])", c)), None)
            p = next((j for j, c in enumerate(names) if j != w and re.match(r"(p\b|p[ _\[(]|power)", c)), None)
            if w is None or p is None:
                continue
            ct = next((j for j, c in enumerate(names) if re.match(r"(ct|cₜ|thrust)", c)), None)
            use = {"ws": w, "power_kw": p, **({"ct": ct} if ct is not None else {})}
            num = lambda x: str(x).strip().strip('"').replace(",", ".")
            t = pd.DataFrame({k: pd.to_numeric([num(x[j]) if len(x) > j else "" for x in rows[i + 1:]], errors="coerce")
                              for k, j in use.items()}).dropna(subset=["ws", "power_kw"])
            if len(t) < 3:
                continue
            top = t["power_kw"].max()
            if top < 100:                 # no utility turbine is rated below 100 kW, so this is MW
                t["power_kw"] *= 1000
            elif top > 50000:             # and none above 50 MW, so this is W
                t["power_kw"] /= 1000
            return t.reset_index(drop=True)
    raise ValueError(f"No power curve found in {name}. It needs a column for wind speed and one for power, with a header row.")
