"""Plotly figures. Functions take tidy DataFrames from analysis.py and return go.Figure."""
from __future__ import annotations

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import (DURATION_COLORS, DURATIONS, HORIZON_LABELS, HORIZONS, WHEN_COLORS,
                     WHEN_ORDER, color, label)

INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e6e5e0"


def _style(fig, height: int) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=50, b=10), plot_bgcolor="white",
        font=dict(size=13, color=INK), barmode="group",
        legend=dict(orientation="h", yanchor="top", y=-0.12, x=0),
    )
    fig.update_xaxes(showline=True, linecolor=MUTED)
    fig.update_yaxes(gridcolor=GRID, zeroline=True, zerolinecolor=MUTED)
    return fig


def _err(std):
    return dict(type="data", array=[0 if s != s else s for s in std], visible=True,
                color=MUTED, thickness=1)


def mae_bars(tbl, variants, height: int = 420) -> go.Figure:
    """Grouped MAE bars by horizon, normal vs disrupted period (tbl from mae_summary)."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Normal period", "Disrupted period"))
    xs = [HORIZON_LABELS[h] for h in HORIZONS]
    for v in variants:
        for col, period in enumerate(["normal", "disrupted"], start=1):
            d = tbl[(tbl["variant"] == v) & (tbl["period"] == period)].set_index("horizon").reindex(HORIZONS)
            fig.add_trace(go.Bar(
                name=label(v), x=xs, y=d["mae_mean"].tolist(), error_y=_err(d["mae_std"].tolist()),
                marker_color=color(v), legendgroup=v, showlegend=(col == 1),
                hovertemplate="%{y:.3f} mph"), row=1, col=col)
    fig.update_yaxes(title_text="MAE (mph), mean ± std over seeds", row=1, col=1)
    return _style(fig, height)


def gain_bars(summary, variants, durations=(9, 24), height: int = 400) -> go.Figure:
    """Gain vs static for several blockage lengths side by side (summary from summarize_gains)."""
    fig = go.Figure()
    xs = [label(v) for v in variants]
    for dur in durations:
        d = summary[summary["dur"] == dur].set_index("variant").reindex(variants)
        fig.add_trace(go.Bar(
            name=DURATIONS[dur], x=xs, y=d["gain_mean"].tolist(), error_y=_err(d["gain_std"].tolist()),
            marker_color=DURATION_COLORS[dur], hovertemplate="%{y:+.3f} mph"))
    fig.update_yaxes(title_text="Gain vs static (mph, higher is better)")
    return _style(fig, height)


def variant_bars(df, variants, mean_col: str, std_col: str, ytitle: str,
                 limit=None, limit_label: str = "", fmt: str = "+.3f", unit: str = " mph",
                 height: int = 380) -> go.Figure:
    """One bar per variant in its own colour; optional dashed horizontal limit line."""
    d = df.set_index("variant").reindex(variants)
    fig = go.Figure(go.Bar(
        x=[label(v) for v in variants], y=d[mean_col].tolist(), error_y=_err(d[std_col].tolist()),
        marker_color=[color(v) for v in variants], hovertemplate=f"%{{y:{fmt}}}{unit}"))
    if limit is not None:
        fig.add_hline(y=limit, line_dash="dash", line_color="#c0392b",
                      annotation_text=limit_label, annotation_position="top left")
    fig.update_yaxes(title_text=ytitle)
    fig.update_layout(showlegend=False)
    return _style(fig, height)


def horizon_gain_bars(hg, variants, height: int = 400) -> go.Figure:
    """Disrupted-period gain at 15/30/60 min, one bar per variant (hg from gain_by_horizon)."""
    fig = go.Figure()
    xs = [HORIZON_LABELS[h] for h in HORIZONS]
    for v in variants:
        d = hg[hg["variant"] == v].set_index("horizon").reindex(HORIZONS)
        fig.add_trace(go.Bar(name=label(v), x=xs, y=d["gain_mean"].tolist(),
                             error_y=_err(d["gain_std"].tolist()), marker_color=color(v),
                             hovertemplate="%{y:+.3f} mph"))
    fig.update_yaxes(title_text="Gain vs static (mph, higher is better)")
    return _style(fig, height)


def error_share_bars(df, height: int = 380) -> go.Figure:
    """Stacked share of total absolute error by when the forecast was issued."""
    fig = go.Figure()
    xs = [HORIZON_LABELS[h] for h in HORIZONS]
    for w in WHEN_ORDER:
        d = df[df["when"] == w].set_index("horizon").reindex(HORIZONS)
        fig.add_trace(go.Bar(name=w, x=xs, y=(d["share_of_error"] * 100).tolist(),
                             marker_color=WHEN_COLORS[w], hovertemplate="%{y:.0f} %"))
    fig.update_yaxes(title_text="Share of total absolute error (%)")
    _style(fig, height)
    fig.update_layout(barmode="stack")
    return fig


def error_mae_bars(df, height: int = 380) -> go.Figure:
    fig = go.Figure()
    xs = [HORIZON_LABELS[h] for h in HORIZONS]
    for w in WHEN_ORDER:
        d = df[df["when"] == w].set_index("horizon").reindex(HORIZONS)
        fig.add_trace(go.Bar(name=w, x=xs, y=d["mae"].tolist(), marker_color=WHEN_COLORS[w],
                             hovertemplate="%{y:.1f} mph"))
    fig.update_yaxes(title_text="MAE (mph)")
    return _style(fig, height)


def calibration_scatter(cal, color_by: str, marks=(), height: int = 440) -> go.Figure:
    """Detection rate vs false alarms per day for every calibrated detector configuration."""
    fig = go.Figure()
    for key, d in cal.groupby(color_by):
        fig.add_trace(go.Scatter(
            x=d["false_per_day"].tolist(), y=(d["rate"] * 100).tolist(), mode="markers", name=str(key),
            marker=dict(size=6, opacity=0.55), text=d["config"].tolist(),
            customdata=d["mean_delay"].tolist(),
            hovertemplate="%{text}<br>%{x:.2f} false alarms/day · %{y:.0f} % detected · "
                          "delay %{customdata:.1f} steps<extra></extra>"))
    for name, rows, colr in marks:
        if len(rows):
            fig.add_trace(go.Scatter(
                x=rows["false_per_day"].tolist(), y=(rows["rate"] * 100).tolist(), mode="markers", name=name,
                marker=dict(size=15, symbol="star", color=colr, line=dict(width=1.5, color=INK)),
                hovertemplate=name + "<extra></extra>"))
    fig.update_xaxes(title_text="False alarms per day (lower is better)")
    fig.update_yaxes(title_text="Incidents detected (%)")
    return _style(fig, height)


def tuning_scatter(t, limit: float, height: int = 440) -> go.Figure:
    """Every tuning run: gain vs normal-period cost. Top-left is best."""
    fig = go.Figure()
    for dur in sorted(t["dur"].unique()):
        for ok in (True, False):
            d = t[(t["dur"] == dur) & (t["ok"] == ok)]
            if d.empty:
                continue
            fig.add_trace(go.Scatter(
                x=d["norm15_delta"].tolist(), y=d["dis_gain"].tolist(), mode="markers",
                name=f"{DURATIONS.get(dur, dur)}, {'within limit' if ok else 'over limit'}",
                marker=dict(size=9, symbol="circle" if ok else "x", color=DURATION_COLORS.get(dur, "#888")),
                text=(d["name"] + "<br>" + d["setup"]).tolist(),
                hovertemplate="%{text}<br>gain %{y:+.3f} mph · normal Δ %{x:+.4f} mph<extra></extra>"))
    fig.add_vline(x=limit, line_dash="dash", line_color="#c0392b",
                  annotation_text=f"limit +{limit}", annotation_position="top")
    fig.add_hline(y=0, line_color=MUTED, line_width=1)
    fig.update_xaxes(title_text="Normal-period 15-min MAE change (mph)")
    fig.update_yaxes(title_text="Disrupted gain vs static (mph)")
    return _style(fig, height)


def stage_progress(best, height: int = 380) -> go.Figure:
    """Best valid gain per experiment stage (E0, E1, ...), one line per blockage length."""
    fig = go.Figure()
    for dur in sorted(best["dur"].unique()):
        d = best[best["dur"] == dur]
        fig.add_trace(go.Scatter(x=d["stage"].tolist(), y=d["dis_gain"].tolist(), mode="lines+markers",
                                 name=DURATIONS.get(dur, dur), line=dict(color=DURATION_COLORS.get(dur, "#888")),
                                 hovertemplate="%{x}: %{y:+.3f} mph"))
    fig.update_xaxes(title_text="Experiment (tuning order)", type="category")
    fig.update_yaxes(title_text="Best gain meeting the limit (mph)")
    return _style(fig, height)
