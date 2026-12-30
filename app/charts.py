"""Plotly figures. One axis per chart, thin marks, recessive grid."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

SURFACE = "#191919"
TEXT = "#efefef"
TEXT2 = "#9c9c9c"
GRID = "#2a2a2a"
CRITICAL = "#dc3c3d"


def style(fig: go.Figure, title: str = "", height: int = 340, legend: bool = True) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=TEXT), x=0, xanchor="left"),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, font=dict(color=TEXT2, family="monospace", size=12),
        height=height + (40 if legend else 0), margin=dict(l=50, r=20, t=40 if title else 10, b=90 if legend else 40),
        showlegend=legend,
        legend=dict(orientation="h", y=-0.22, x=0, xanchor="left", yanchor="top", bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified", hoverlabel=dict(bgcolor="#262626", font_color=TEXT),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig


def qc_overview(raw: pd.Series, clean: pd.Series, title: str) -> go.Figure:
    """Raw in grey, values removed by QC in red on top, so the eye goes to what was removed."""
    removed = raw.where(clean.isna() & raw.notna())
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=raw.index, y=raw, name="kept", mode="lines", line=dict(width=1, color="#5a5a5a")))
    fig.add_trace(go.Scattergl(x=removed.index, y=removed, name="removed by QC", mode="markers",
                               marker=dict(size=4, color=CRITICAL)))
    fig.update_layout(hovermode="closest")
    return style(fig, title)
