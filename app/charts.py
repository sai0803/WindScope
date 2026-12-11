"""Plotly figures for the dashboard. One axis per chart, thin marks, recessive grid."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

SURFACE = "#191919"
TEXT = "#efefef"
TEXT2 = "#9c9c9c"
GRID = "#2a2a2a"
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
SEQ_BLUE = ["#1757ac", "#1b64be", "#2370cd", "#257de0", "#338ced", "#519ced", "#6aabf1", "#84b9f3"]
STATUS = {"good": "#0aac23", "warning": "#fbb315", "critical": "#dc3c3d"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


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


def timeseries(df: pd.DataFrame, cols: list[str], title: str, unit: str, resample: str = "1D") -> go.Figure:
    fig = go.Figure()
    d = df[cols].resample(resample).mean()
    for i, c in enumerate(cols):
        fig.add_trace(go.Scatter(x=d.index, y=d[c], name=c, mode="lines", line=dict(width=1.5, color=SERIES[i])))
    fig.update_yaxes(title=unit)
    return style(fig, title, legend=len(cols) > 1)


def qc_overview(raw: pd.Series, clean: pd.Series, title: str) -> go.Figure:
    """Raw in grey, values removed by QC in red on top, so the eye goes to what was removed."""
    removed = raw.where(clean.isna() & raw.notna())
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=raw.index, y=raw, name="kept", mode="lines", line=dict(width=1, color="#5a5a5a")))
    fig.add_trace(go.Scattergl(x=removed.index, y=removed, name="removed by QC", mode="markers",
                               marker=dict(size=4, color=STATUS["critical"])))
    fig.update_layout(hovermode="closest")
    return style(fig, title)


def monthly_bar(series: pd.Series, title: str, unit: str) -> go.Figure:
    fig = go.Figure(go.Bar(x=[MONTHS[m - 1] for m in series.index], y=series.values, marker_color=SERIES[0],
                           hovertemplate="%{x}: %{y:.2f} " + unit + "<extra></extra>"))
    fig.update_yaxes(title=unit)
    fig.update_layout(bargap=0.25)
    return style(fig, title, legend=False)


def heatmap(mat: pd.DataFrame, title: str, unit: str) -> go.Figure:
    fig = go.Figure(go.Heatmap(z=mat.values, x=list(mat.columns), y=[MONTHS[m - 1] for m in mat.index],
                               colorscale=[[0, "#0e1f33"], [0.5, "#2370cd"], [1, "#cce3fd"]],
                               colorbar=dict(title=unit), hovertemplate="%{y} %{x}:00  %{z:.2f} " + unit + "<extra></extra>"))
    fig.update_xaxes(title="hour")
    fig.update_layout(hovermode="closest")
    return style(fig, title, legend=False)


def rose(table: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure()
    for i, col in enumerate(table.columns):
        lo, hi = col.left, col.right
        name = f"{lo:g}+ m/s" if np.isinf(hi) else f"{lo:g}-{hi:g} m/s"
        fig.add_trace(go.Barpolar(r=table[col].values, theta=[float(t) for t in table.index], name=name,
                                  marker_color=SEQ_BLUE[i % len(SEQ_BLUE)], marker_line_color=SURFACE, marker_line_width=1,
                                  hovertemplate="%{theta} deg: %{r:.1f}%<extra>" + name + "</extra>"))
    fig.update_layout(polar=dict(bgcolor=SURFACE, angularaxis=dict(direction="clockwise", rotation=90, gridcolor=GRID),
                                 radialaxis=dict(gridcolor=GRID, ticksuffix="%")), hovermode="closest")
    style(fig, title, height=460)
    fig.update_layout(legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center", yanchor="top"))
    return fig


def weibull_hist(v: pd.Series, fits: dict, title: str) -> go.Figure:
    from windscope import weibull
    v = v.dropna()
    edges = np.arange(0, np.ceil(v.max()) + 1, 1.0)
    hist, _ = np.histogram(v, edges, density=True)
    x = np.linspace(0.01, edges[-1], 300)
    fig = go.Figure(go.Bar(x=edges[:-1] + 0.5, y=hist, name="measured", marker_color="#3a3a3a",
                           hovertemplate="%{x:.1f} m/s: %{y:.3f}<extra></extra>"))
    for i, (name, (k, A)) in enumerate(fits.items()):
        fig.add_trace(go.Scatter(x=x, y=weibull.pdf(x, k, A), mode="lines", name=f"{name} k={k:.2f} A={A:.2f}",
                                 line=dict(width=2, color=SERIES[i])))
    fig.update_xaxes(title="wind speed (m/s)")
    fig.update_yaxes(title="probability density")
    fig.update_layout(bargap=0.05)
    return style(fig, title)


def profile(means: dict, alpha: float, hub: float, title: str) -> go.Figure:
    h = np.array(sorted(means))
    v = np.array([means[x] for x in h])
    hh = np.linspace(min(h.min(), hub) * 0.8, max(h.max(), hub) * 1.1, 100)
    fit = v[-1] * (hh / h[-1]) ** alpha
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fit, y=hh, mode="lines", name=f"power law alpha={alpha:.3f}", line=dict(width=2, color=SERIES[0])))
    fig.add_trace(go.Scatter(x=v, y=h, mode="markers", name="measured", marker=dict(size=10, color=SERIES[1])))
    fig.add_hline(y=hub, line=dict(color=TEXT2, dash="dot", width=1), annotation_text=f"hub {hub:g} m", annotation_font_color=TEXT2)
    fig.update_xaxes(title="mean wind speed (m/s)")
    fig.update_yaxes(title="height (m)")
    fig.update_layout(hovermode="closest")
    return style(fig, title)


def line_xy(x, y, title: str, xt: str, yt: str, name: str = "", color: int = 0) -> go.Figure:
    fig = go.Figure(go.Scatter(x=x, y=y, mode="lines+markers", name=name, line=dict(width=2, color=SERIES[color]),
                               marker=dict(size=8)))
    fig.update_xaxes(title=xt)
    fig.update_yaxes(title=yt)
    return style(fig, title, legend=False)


def power_curve(pc, title: str) -> go.Figure:
    fig = go.Figure(go.Scatter(x=pc.ws, y=pc.power_kw, mode="lines", line=dict(width=2, color=SERIES[0]), name=pc.name))
    fig.update_xaxes(title="wind speed (m/s)")
    fig.update_yaxes(title="power (kW)")
    return style(fig, title, legend=False)


def waterfall(steps: list, title: str) -> go.Figure:
    names = [s[0].replace("_", " ") for s in steps]
    vals = [s[1] / 1e3 for s in steps]
    measure = ["absolute"] + ["relative"] * (len(steps) - 2) + ["total"]
    fig = go.Figure(go.Waterfall(x=names, y=vals, measure=measure, connector=dict(line=dict(color=GRID)),
                                 increasing=dict(marker_color=SERIES[0]), decreasing=dict(marker_color=SERIES[1]),
                                 totals=dict(marker_color=SERIES[0]),
                                 hovertemplate="%{x}: %{y:.1f} GWh<extra></extra>"))
    fig.update_yaxes(title="GWh/yr")
    fig.update_layout(hovermode="closest")
    return style(fig, title, legend=False)


def exceedance(p: dict, title: str) -> go.Figure:
    from scipy.stats import norm
    p50, s = p["P50"], p["sigma_%"] / 100
    x = np.linspace(1, 99, 99)
    y = p50 * (1 - norm.ppf(x / 100) * s) / 1e3
    fig = go.Figure(go.Scatter(x=x, y=y, mode="lines", line=dict(width=2, color=SERIES[0]),
                               hovertemplate="P%{x:.0f}: %{y:.1f} GWh<extra></extra>"))
    for lvl in (50, 75, 90):
        fig.add_trace(go.Scatter(x=[lvl], y=[p[f"P{lvl}"] / 1e3], mode="markers+text", text=[f"P{lvl}"],
                                 textposition="top right", textfont=dict(color=TEXT), marker=dict(size=9, color=SERIES[1]),
                                 hoverinfo="skip"))
    fig.update_xaxes(title="probability of exceedance (%)")
    fig.update_yaxes(title="net AEP (GWh/yr)")
    return style(fig, title, legend=False)


def scenario_bars(df: pd.DataFrame, col: str, title: str, unit: str) -> go.Figure:
    """Horizontal bars so long scenario names stay readable."""
    fig = go.Figure(go.Bar(y=df.index, x=df[col], orientation="h", marker_color=SERIES[0],
                           text=[f"{v:,.1f}" for v in df[col]], textposition="outside", textfont=dict(color=TEXT),
                           hovertemplate="%{y}: %{x:,.1f} " + unit + "<extra></extra>"))
    fig.update_xaxes(title=unit, range=[0, df[col].max() * 1.2])
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(bargap=0.35, hovermode="closest", margin=dict(l=180))
    return style(fig, title, height=60 + 36 * len(df), legend=False)


CATEGORY_COLORS = {"normal": "#4a4a4a", "downtime": SERIES[7], "curtailment": SERIES[3], "underperformance": SERIES[1],
                   "overperformance_or_sensor": SERIES[6], "outlier": SERIES[2]}


def anomaly_scatter(res: pd.DataFrame, title: str) -> go.Figure:
    """Power vs wind speed, one trace per category so the legend names each colour."""
    fig = go.Figure()
    curve = res.attrs.get("curve")
    for cat, color in CATEGORY_COLORS.items():
        d = res[res["category"] == cat]
        if d.empty:
            continue
        fig.add_trace(go.Scattergl(x=d["wind_speed"], y=d["power_kw"], mode="markers", name=f"{cat} ({len(d)})",
                                   marker=dict(size=4 if cat == "normal" else 5, color=color,
                                               opacity=0.35 if cat == "normal" else 0.9),
                                   hovertemplate="%{x:.1f} m/s, %{y:.0f} kW<extra>" + cat + "</extra>"))
    if curve is not None:
        fig.add_trace(go.Scattergl(x=curve.index, y=curve["median"], mode="lines", name="empirical curve",
                                 line=dict(width=2, color=TEXT)))
    fig.update_xaxes(title="nacelle wind speed (m/s)")
    fig.update_yaxes(title="power (kW)")
    fig.update_layout(hovermode="closest")
    return style(fig, title, height=460)
