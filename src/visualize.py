"""Generate interactive Plotly charts as standalone HTML fragments.

Each chart is written to website/charts/<name>.html and embedded into the
final page via <iframe> or <div>.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

CHART_DIR = os.path.join(os.path.dirname(__file__), "..", "website", "charts")
os.makedirs(CHART_DIR, exist_ok=True)

# Unified academic/whitepaper palette
COLORS = {
    "primary": "#1a4d7a",
    "accent": "#d4a017",
    "success": "#2d8659",
    "danger": "#b23a48",
    "neutral": "#6b7280",
    "grid": "#e5e7eb",
    "bg": "#ffffff",
}

LAYOUT = dict(
    template="plotly_white",
    font=dict(family="Georgia, serif", size=13, color="#1f2937"),
    margin=dict(l=60, r=30, t=50, b=50),
    paper_bgcolor=COLORS["bg"],
    plot_bgcolor=COLORS["bg"],
    xaxis=dict(gridcolor=COLORS["grid"], showgrid=True),
    yaxis=dict(gridcolor=COLORS["grid"], showgrid=True),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    hovermode="x unified",
)


def _save(fig: go.Figure, name: str) -> str:
    path = os.path.join(CHART_DIR, f"{name}.html")
    fig.write_html(path, include_plotlyjs="cdn", full_html=True,
                   config={"displayModeBar": False, "responsive": True})
    return path


def plot_prices(prices: pd.DataFrame, y_col: str, x_col: str) -> str:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=prices.index, y=prices[y_col],
                             name=y_col, line=dict(color=COLORS["primary"], width=1.5)),
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=prices.index, y=prices[x_col],
                             name=x_col, line=dict(color=COLORS["accent"], width=1.5)),
                  secondary_y=True)
    fig.update_layout(title=f"Historical Close Prices — {y_col} vs {x_col}",
                      height=380, **LAYOUT)
    fig.update_yaxes(title_text=f"{y_col} (USD)", secondary_y=False)
    fig.update_yaxes(title_text=f"{x_col} (USD)", secondary_y=True)
    return _save(fig, "prices")


def plot_beta(beta: pd.Series, ols_beta: float) -> str:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=beta.index, y=beta.values,
                             name="Kalman β(t)", line=dict(color=COLORS["primary"], width=1.8)))
    fig.add_hline(y=ols_beta, line_dash="dash", line_color=COLORS["neutral"],
                  annotation_text=f"Static OLS β = {ols_beta:.3f}",
                  annotation_position="top right")
    fig.update_layout(title="Dynamic Hedge Ratio β(t) — Kalman Filter Estimate",
                      height=360, yaxis_title="β", xaxis_title="Date", **LAYOUT)
    return _save(fig, "beta")


def plot_zscore(z: pd.Series, entry_z: float, stop_z: float,
                ledger: pd.DataFrame, warmup: int = 100) -> str:
    # Drop the first `warmup` bars: before the Kalman filter has converged,
    # the forecast variance Q_t is ~0, so z blows up to ±O(100).  These
    # values are not tradeable (the warmup block in backtest.py skips them)
    # and would destroy the y-axis scale if plotted.
    z_plot = z.iloc[warmup:]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=z_plot.index, y=z_plot.values, name="z-score",
                             line=dict(color=COLORS["primary"], width=1.2)))
    # horizontal guides — annotations placed at distinct positions so they
    # don't stack in the corner
    for level, color, label, pos in [
        (entry_z,  COLORS["accent"], f"Entry +{entry_z}", "top left"),
        (-entry_z, COLORS["accent"], f"Entry -{entry_z}", "bottom left"),
        (stop_z,   COLORS["danger"], f"Stop +{stop_z}",   "top right"),
        (-stop_z,  COLORS["danger"], f"Stop -{stop_z}",   "bottom right"),
        (0,        COLORS["neutral"], "Exit 0",           "top right"),
    ]:
        fig.add_hline(y=level, line_dash="dot", line_color=color, line_width=1,
                      annotation_text=label, annotation_position=pos,
                      annotation_font_size=11)

    # Mark entries
    if len(ledger):
        longs = ledger[ledger["direction"] == "LONG_SPREAD"]
        shorts = ledger[ledger["direction"] == "SHORT_SPREAD"]
        fig.add_trace(go.Scatter(x=longs["entry_date"], y=longs["entry_z"],
                                 mode="markers", name="Long-spread entry",
                                 marker=dict(symbol="triangle-up", size=8, color=COLORS["success"])))
        fig.add_trace(go.Scatter(x=shorts["entry_date"], y=shorts["entry_z"],
                                 mode="markers", name="Short-spread entry",
                                 marker=dict(symbol="triangle-down", size=8, color=COLORS["danger"])))
    # Clamp y-axis to ±max(|z|, stop_z + 0.5) — defensive in case a single
    # post-warmup outlier would still distort the view.
    y_max = max(float(z_plot.abs().max()), stop_z + 0.5)
    y_max = min(y_max, 8.0)
    fig.update_layout(title="Standardized Spread (z-score) with Trade Entries",
                      height=380, yaxis_title="z", xaxis_title="Date",
                      yaxis_range=[-y_max, y_max], **LAYOUT)
    return _save(fig, "zscore")


def plot_equity(equity: pd.DataFrame) -> str:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=equity.index, y=equity["equity"],
                             name="Cumulative P&L", fill="tozeroy",
                             line=dict(color=COLORS["primary"], width=2),
                             fillcolor="rgba(26, 77, 122, 0.12)"))
    fig.update_layout(title="Cumulative P&L (USD, per $10,000 capital base)",
                      height=380, yaxis_title="USD", xaxis_title="Date", **LAYOUT)
    return _save(fig, "equity")


def plot_drawdown(drawdown: pd.Series) -> str:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=drawdown.index, y=drawdown.values,
                             name="Drawdown", fill="tozeroy",
                             line=dict(color=COLORS["danger"], width=1.5),
                             fillcolor="rgba(178, 58, 72, 0.15)"))
    fig.update_layout(title="Drawdown from Peak (USD)", height=300,
                      yaxis_title="USD", xaxis_title="Date", **LAYOUT)
    return _save(fig, "drawdown")


def plot_trade_pnl_hist(ledger: pd.DataFrame) -> str:
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=ledger["net_pnl"], nbinsx=30,
                               marker_color=COLORS["primary"],
                               marker_line=dict(color="white", width=1)))
    fig.add_vline(x=0, line_dash="dash", line_color=COLORS["neutral"])
    fig.add_vline(x=ledger["net_pnl"].mean(), line_dash="dot", line_color=COLORS["accent"],
                  annotation_text=f"Mean ${ledger['net_pnl'].mean():.2f}",
                  annotation_position="top right")
    fig.update_layout(title="Per-Trade Net P&L Distribution",
                      height=320, yaxis_title="Count", xaxis_title="USD", **LAYOUT)
    return _save(fig, "pnl_hist")


def plot_fate_pie(ledger: pd.DataFrame) -> str:
    fates = ledger["fate"].value_counts()
    colors_map = {"SUCCESS": COLORS["success"], "STOPLOSS": COLORS["danger"],
                  "TIMEOUT": COLORS["neutral"], "OPEN": COLORS["accent"]}
    fig = go.Figure(data=[go.Pie(labels=fates.index, values=fates.values,
                                  marker=dict(colors=[colors_map.get(f, "#999") for f in fates.index],
                                              line=dict(color="white", width=2)),
                                  textinfo="label+percent", hole=0.45)])
    fig.update_layout(title="Trade Fates", height=320, **LAYOUT)
    return _save(fig, "fates")


def plot_hold_time(ledger: pd.DataFrame) -> str:
    fig = go.Figure()
    for fate, color in [("SUCCESS", COLORS["success"]),
                        ("STOPLOSS", COLORS["danger"]),
                        ("TIMEOUT", COLORS["neutral"])]:
        sub = ledger[ledger["fate"] == fate]
        if len(sub):
            fig.add_trace(go.Histogram(x=sub["hold_days"], name=fate,
                                       marker_color=color, opacity=0.75,
                                       xbins=dict(start=0, end=25, size=1)))
    fig.update_layout(title="Holding Period by Trade Fate",
                      barmode="stack", height=320,
                      xaxis_title="Days held", yaxis_title="Count", **LAYOUT)
    return _save(fig, "hold_time")


def plot_rolling_sharpe(equity: pd.DataFrame, window: int = 63) -> str:
    """Rolling 3-month Sharpe — used as a live-monitoring diagnostic."""
    pnl = equity["equity"].diff().fillna(0.0)
    roll_sharpe = (pnl.rolling(window).mean() / pnl.rolling(window).std()) * np.sqrt(252)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=roll_sharpe.index, y=roll_sharpe.values,
                             name=f"{window}-day rolling Sharpe",
                             line=dict(color=COLORS["primary"], width=1.5)))
    fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])
    fig.add_hline(y=1, line_dash="dot", line_color=COLORS["success"],
                  annotation_text="Sharpe = 1")
    fig.update_layout(title=f"Rolling {window}-Day Sharpe Ratio (Live-Monitoring Diagnostic)",
                      height=320, yaxis_title="Sharpe", xaxis_title="Date", **LAYOUT)
    return _save(fig, "rolling_sharpe")
