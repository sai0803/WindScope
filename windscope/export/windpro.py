"""The clean time series as a file WindPRO reads.

Tab separated, one column per signal, removed values left blank. Import in WindPRO through Meteo object > Import file >
generic ASCII, mapping each column once; save the import filter for the next mast.
"""
from __future__ import annotations

import pandas as pd


def timeseries_txt(df: pd.DataFrame, columns: list[str] | None = None, decimals: int = 3) -> str:
    cols = columns or list(df.columns)
    out = df[cols].round(decimals)
    out.index = out.index.strftime("%Y-%m-%d %H:%M")
    return out.to_csv(sep="\t", na_rep="", index_label="Timestamp", lineterminator="\n")
