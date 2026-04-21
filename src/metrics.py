"""Performance metrics for a backtest result."""
from __future__ import annotations

import numpy as np
import pandas as pd


TRADING_DAYS = 252


def compute_metrics(equity: pd.DataFrame, ledger: pd.DataFrame,
                    capital_base: float = 10_000.0) -> dict:
    eq = equity["equity"]
    daily_pnl = eq.diff().fillna(0.0)
    daily_ret = daily_pnl / capital_base  # return on per-trade capital base

    # Sharpe (daily P&L / daily vol, annualized)
    if daily_pnl.std() > 0:
        sharpe = (daily_pnl.mean() / daily_pnl.std()) * np.sqrt(TRADING_DAYS)
    else:
        sharpe = float("nan")

    # Drawdown
    peak = eq.cummax()
    drawdown = eq - peak
    dd_pct = drawdown / (capital_base + peak.abs().max())

    total_return_dollars = float(eq.iloc[-1])
    total_return_pct = total_return_dollars / capital_base * 100

    # Annualized stats
    n_years = (eq.index[-1] - eq.index[0]).days / 365.25
    ann_pnl = total_return_dollars / n_years if n_years > 0 else 0.0
    ann_vol = daily_pnl.std() * np.sqrt(TRADING_DAYS)
    ann_return_pct = ann_pnl / capital_base * 100

    # Sortino
    downside = daily_pnl[daily_pnl < 0]
    sortino = (daily_pnl.mean() / downside.std()) * np.sqrt(TRADING_DAYS) if len(downside) > 1 and downside.std() > 0 else float("nan")

    # Ledger stats
    n_trades = len(ledger)
    fates = ledger["fate"].value_counts().to_dict() if n_trades else {}
    win_rate = (ledger["net_pnl"] > 0).mean() * 100 if n_trades else 0.0
    avg_pnl = ledger["net_pnl"].mean() if n_trades else 0.0
    avg_ret_pct = ledger["return_pct"].mean() if n_trades else 0.0
    avg_hold = ledger["hold_days"].mean() if n_trades else 0.0

    wins = ledger[ledger["net_pnl"] > 0]["net_pnl"]
    losses = ledger[ledger["net_pnl"] <= 0]["net_pnl"]
    avg_win = wins.mean() if len(wins) else 0.0
    avg_loss = losses.mean() if len(losses) else 0.0
    profit_factor = (wins.sum() / -losses.sum()) if len(losses) and losses.sum() < 0 else float("inf")

    # Calmar
    max_dd_dollars = float(drawdown.min())
    calmar = ann_pnl / -max_dd_dollars if max_dd_dollars < 0 else float("inf")

    return {
        "sharpe_ratio": round(float(sharpe), 3),
        "sortino_ratio": round(float(sortino), 3),
        "calmar_ratio": round(float(calmar), 3),
        "total_return_dollars": round(total_return_dollars, 2),
        "total_return_pct": round(total_return_pct, 3),
        "annualized_return_dollars": round(ann_pnl, 2),
        "annualized_return_pct": round(ann_return_pct, 3),
        "annualized_volatility_dollars": round(float(ann_vol), 2),
        "max_drawdown_dollars": round(max_dd_dollars, 2),
        "max_drawdown_pct": round(float(dd_pct.min() * 100), 3),
        "n_trades": int(n_trades),
        "n_success": int(fates.get("SUCCESS", 0)),
        "n_stoploss": int(fates.get("STOPLOSS", 0)),
        "n_timeout": int(fates.get("TIMEOUT", 0)),
        "success_rate_pct": round(fates.get("SUCCESS", 0) / n_trades * 100, 2) if n_trades else 0.0,
        "stoploss_rate_pct": round(fates.get("STOPLOSS", 0) / n_trades * 100, 2) if n_trades else 0.0,
        "timeout_rate_pct": round(fates.get("TIMEOUT", 0) / n_trades * 100, 2) if n_trades else 0.0,
        "win_rate_pct": round(float(win_rate), 2),
        "avg_pnl_per_trade_dollars": round(float(avg_pnl), 2),
        "avg_return_per_trade_pct": round(float(avg_ret_pct), 4),
        "avg_hold_days": round(float(avg_hold), 2),
        "avg_win_dollars": round(float(avg_win), 2),
        "avg_loss_dollars": round(float(avg_loss), 2),
        "profit_factor": round(float(profit_factor), 2) if np.isfinite(profit_factor) else None,
        "n_years": round(float(n_years), 2),
        "drawdown_series": drawdown,
    }
