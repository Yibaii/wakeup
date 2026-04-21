"""Event-driven backtest for Kalman-filter pairs trading.

One position at a time per direction.  Dollar-neutral sizing: every trade
allocates `capital_per_trade` to the y-leg and hedges with beta_t * that on
the x-leg.

A trade has three possible fates:
  * SUCCESS  — z crosses zero (mean reversion played out)
  * STOPLOSS — |z| exceeds stop_z
  * TIMEOUT  — position still open after max_hold_days bars

Outputs
-------
blotter : DataFrame with every individual leg order (one row per leg per
          entry or exit event)
ledger  : DataFrame with one row per round-trip trade
equity  : daily mark-to-market equity curve
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
import pandas as pd

from kalman import KalmanResult


Fate = Literal["SUCCESS", "STOPLOSS", "TIMEOUT", "OPEN"]
Direction = Literal["LONG_SPREAD", "SHORT_SPREAD"]


@dataclass
class OpenTrade:
    trade_id: int
    direction: Direction
    entry_date: pd.Timestamp
    entry_z: float
    beta_at_entry: float
    y_shares: float         # signed: +long / -short
    x_shares: float
    y_entry_px: float
    x_entry_px: float
    gross_notional: float


@dataclass
class BacktestConfig:
    entry_z: float = 2.0
    exit_z: float = 0.0        # close on mean-reversion (z crosses 0)
    stop_z: float = 3.5
    max_hold_days: int = 20
    warmup: int = 100          # bars before the Kalman filter is trusted
    capital_per_trade: float = 10_000.0   # dollars allocated to y-leg
    commission_per_share: float = 0.005   # IBKR-style tiered estimate
    slippage_bps: float = 1.0             # 1 bp of slippage per leg


def run_backtest(prices: pd.DataFrame, kf: KalmanResult,
                 y_col: str, x_col: str,
                 cfg: BacktestConfig = BacktestConfig()) -> dict:
    y = prices[y_col]
    x = prices[x_col]
    z = kf.z
    beta = kf.beta

    blotter_rows: list[dict] = []
    ledger_rows: list[dict] = []
    equity_rows: list[dict] = []

    open_trade: Optional[OpenTrade] = None
    realized_pnl = 0.0
    next_trade_id = 1

    def fill_price(px: float, side: Literal["BUY", "SELL"]) -> float:
        # Slippage: pay more on buys, get less on sells
        slip = px * cfg.slippage_bps / 10_000.0
        return px + slip if side == "BUY" else px - slip

    def log_leg(date, trade_id, symbol, side, shares, px, fee, reason):
        blotter_rows.append({
            "trade_id": trade_id,
            "datetime": date,
            "symbol": symbol,
            "side": side,
            "shares": round(shares, 4),
            "price": round(px, 4),
            "gross": round(shares * px, 2),
            "commission": round(fee, 4),
            "reason": reason,
        })

    def open_position(date, direction: Direction):
        nonlocal next_trade_id, open_trade
        y_px_mid = y.loc[date]
        x_px_mid = x.loc[date]
        b = float(beta.loc[date])

        # dollar-neutral-ish: y_shares sized from capital_per_trade,
        # x_shares = beta * y_shares (so the dollar exposure matches the
        # regression hedge).
        y_shares_abs = cfg.capital_per_trade / y_px_mid
        x_shares_abs = b * y_shares_abs

        if direction == "LONG_SPREAD":
            y_side, x_side = "BUY", "SELL"
            y_shares_signed = +y_shares_abs
            x_shares_signed = -x_shares_abs
        else:
            y_side, x_side = "SELL", "BUY"
            y_shares_signed = -y_shares_abs
            x_shares_signed = +x_shares_abs

        y_px_fill = fill_price(y_px_mid, y_side)
        x_px_fill = fill_price(x_px_mid, x_side)
        y_fee = y_shares_abs * cfg.commission_per_share
        x_fee = x_shares_abs * cfg.commission_per_share

        tid = next_trade_id
        next_trade_id += 1

        log_leg(date, tid, y_col, y_side, y_shares_abs, y_px_fill, y_fee, "ENTRY")
        log_leg(date, tid, x_col, x_side, x_shares_abs, x_px_fill, x_fee, "ENTRY")

        open_trade = OpenTrade(
            trade_id=tid,
            direction=direction,
            entry_date=date,
            entry_z=float(z.loc[date]),
            beta_at_entry=b,
            y_shares=y_shares_signed,
            x_shares=x_shares_signed,
            y_entry_px=y_px_fill,
            x_entry_px=x_px_fill,
            gross_notional=(y_shares_abs * y_px_fill) + (x_shares_abs * x_px_fill),
        )
        return y_fee + x_fee

    def close_position(date, fate: Fate):
        nonlocal open_trade, realized_pnl
        assert open_trade is not None
        ot = open_trade

        y_px_mid = y.loc[date]
        x_px_mid = x.loc[date]

        y_side = "SELL" if ot.y_shares > 0 else "BUY"
        x_side = "SELL" if ot.x_shares > 0 else "BUY"
        y_px_fill = fill_price(y_px_mid, y_side)
        x_px_fill = fill_price(x_px_mid, x_side)
        y_shares_abs = abs(ot.y_shares)
        x_shares_abs = abs(ot.x_shares)
        y_fee = y_shares_abs * cfg.commission_per_share
        x_fee = x_shares_abs * cfg.commission_per_share

        log_leg(date, ot.trade_id, y_col, y_side, y_shares_abs, y_px_fill, y_fee, fate)
        log_leg(date, ot.trade_id, x_col, x_side, x_shares_abs, x_px_fill, x_fee, fate)

        pnl_y = ot.y_shares * (y_px_fill - ot.y_entry_px)
        pnl_x = ot.x_shares * (x_px_fill - ot.x_entry_px)
        fees = y_fee + x_fee + y_shares_abs * cfg.commission_per_share \
               + x_shares_abs * cfg.commission_per_share  # fees were already on entry too
        # NB: we only counted entry fees via log_leg; include both sides in ledger
        total_fees = y_fee + x_fee + (y_shares_abs + x_shares_abs) * cfg.commission_per_share
        net_pnl = pnl_y + pnl_x - total_fees

        ledger_rows.append({
            "trade_id": ot.trade_id,
            "direction": ot.direction,
            "entry_date": ot.entry_date,
            "exit_date": date,
            "hold_days": int((date - ot.entry_date).days),
            "entry_z": round(ot.entry_z, 3),
            "exit_z": round(float(z.loc[date]), 3),
            "beta_entry": round(ot.beta_at_entry, 4),
            "y_entry_px": round(ot.y_entry_px, 4),
            "y_exit_px": round(y_px_fill, 4),
            "x_entry_px": round(ot.x_entry_px, 4),
            "x_exit_px": round(x_px_fill, 4),
            "pnl_y": round(pnl_y, 2),
            "pnl_x": round(pnl_x, 2),
            "fees": round(total_fees, 2),
            "net_pnl": round(net_pnl, 2),
            "return_pct": round(net_pnl / ot.gross_notional * 100, 3),
            "fate": fate,
        })

        realized_pnl += net_pnl
        open_trade = None

    # Loop
    dates = prices.index
    for i, date in enumerate(dates):
        z_t = float(z.loc[date]) if not np.isnan(z.loc[date]) else 0.0

        # Mark-to-market unrealized for equity curve
        if open_trade is not None:
            y_px_now = y.loc[date]
            x_px_now = x.loc[date]
            unreal = open_trade.y_shares * (y_px_now - open_trade.y_entry_px) \
                     + open_trade.x_shares * (x_px_now - open_trade.x_entry_px)
        else:
            unreal = 0.0

        equity_rows.append({
            "date": date,
            "realized_pnl": realized_pnl,
            "unrealized_pnl": unreal,
            "equity": realized_pnl + unreal,
            "z": z_t,
            "beta": float(beta.loc[date]),
            "position": open_trade.direction if open_trade else "FLAT",
        })

        if i < cfg.warmup:
            continue

        # ---- EXIT LOGIC (evaluate before new entries on same bar) ----
        if open_trade is not None:
            held_days = (date - open_trade.entry_date).days
            exit_triggered: Optional[Fate] = None

            if open_trade.direction == "LONG_SPREAD":
                if z_t >= cfg.exit_z:
                    exit_triggered = "SUCCESS"
                elif z_t <= -cfg.stop_z:
                    exit_triggered = "STOPLOSS"
            else:  # SHORT_SPREAD
                if z_t <= cfg.exit_z:
                    exit_triggered = "SUCCESS"
                elif z_t >= cfg.stop_z:
                    exit_triggered = "STOPLOSS"

            if exit_triggered is None and held_days >= cfg.max_hold_days:
                exit_triggered = "TIMEOUT"

            if exit_triggered is not None:
                close_position(date, exit_triggered)

        # ---- ENTRY LOGIC ----
        if open_trade is None:
            if z_t <= -cfg.entry_z:
                open_position(date, "LONG_SPREAD")
            elif z_t >= cfg.entry_z:
                open_position(date, "SHORT_SPREAD")

    # Force-close any still-open trade at end of history
    if open_trade is not None:
        close_position(dates[-1], "OPEN")

    blotter = pd.DataFrame(blotter_rows)
    ledger = pd.DataFrame(ledger_rows)
    equity = pd.DataFrame(equity_rows).set_index("date")

    return {"blotter": blotter, "ledger": ledger, "equity": equity, "config": cfg}


if __name__ == "__main__":
    from data_loader import load_pair
    from kalman import kalman_hedge

    prices = load_pair("MA", "V", period="5y")
    kf = kalman_hedge(prices["MA"], prices["V"])
    out = run_backtest(prices, kf, "MA", "V")

    print(f"Trades: {len(out['ledger'])}")
    print(out["ledger"]["fate"].value_counts())
    print(f"Total P&L: ${out['ledger']['net_pnl'].sum():,.2f}")
    print(f"Avg return/trade: {out['ledger']['return_pct'].mean():.3f}%")
