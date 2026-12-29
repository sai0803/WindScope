"""Exports that WindPRO (and WAsP / Windographer) read directly.

1. Clean time series: tab-separated, one column per signal, QC-removed values
   left blank. Import in WindPRO through Meteo object > Import file > generic
   ASCII, mapping each column once; save the import filter for the next mast.
2. WAsP observed wind climate (.tab): sector frequencies and speed histogram
   for one height, the format WAsP and WindPRO's ATLAS / WAsP-based modules accept.
3. QC log: flagged periods with reason, for the report annex.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..resource import sector_of


def timeseries_txt(df: pd.DataFrame, columns: list[str] | None = None, decimals: int = 3) -> str:
    cols = columns or list(df.columns)
    out = df[cols].round(decimals)
    out.index = out.index.strftime("%Y-%m-%d %H:%M")
    return out.to_csv(sep="\t", na_rep="", index_label="Timestamp", lineterminator="\n")


def wasp_tab(ws: pd.Series, wd: pd.Series, lat: float, lon: float, height: float, description: str,
             n_sectors: int = 12, bin_width: float = 1.0, max_speed: float = 30.0) -> str:
    """WAsP .tab: line 3 = sectors, speed factor, direction offset; line 4 = sector frequency (%);
    then per speed bin: upper bin edge and per-mille frequency within each sector."""
    d = pd.DataFrame({"ws": ws, "wd": wd}).dropna()
    d = d[d["ws"] >= 0]
    if d.empty:
        raise ValueError("no records with both a valid speed and a valid direction")
    if lat is None or lon is None:
        raise ValueError("the site latitude and longitude are not set")
    d["sec"] = sector_of(d["wd"], n_sectors).astype(int)
    edges = np.arange(0, max_speed + bin_width, bin_width)
    freq = d["sec"].value_counts(normalize=True).reindex(range(n_sectors), fill_value=0) * 100
    lines = [description, f"{lat:.5f} {lon:.5f} {height:g}", f"{n_sectors} 1.00 0.00",
             " ".join(f"{f:.2f}" for f in freq)]
    table = np.zeros((len(edges) - 1, n_sectors))
    for s in range(n_sectors):
        v = d.loc[d["sec"] == s, "ws"].clip(upper=max_speed - 1e-9)
        if len(v):
            h, _ = np.histogram(v, edges)
            table[:, s] = h / len(v) * 1000
    last = int(np.max(np.nonzero(table.sum(axis=1))[0])) + 1 if table.any() else 1
    for i in range(last):
        lines.append(f"{edges[i + 1]:g} " + " ".join(f"{x:.2f}" for x in table[i]))
    return "\n".join(lines) + "\n"


def read_wasp_tab(text: str) -> dict:
    """Parse a .tab back (used in tests and to check a file before sending it)."""
    L = [l.split() for l in text.strip().splitlines()]
    n = int(L[2][0])
    return {"description": " ".join(L[0]), "lat": float(L[1][0]), "lon": float(L[1][1]), "height": float(L[1][2]),
            "sectors": n, "freq": [float(x) for x in L[3]],
            "bins": [float(r[0]) for r in L[4:]], "table": np.array([[float(x) for x in r[1:]] for r in L[4:]])}
