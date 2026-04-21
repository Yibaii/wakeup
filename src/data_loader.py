"""Historical data loader.

Primary path: Interactive Brokers via the `sb` helper wrapper shown in the
course material.  Fallback: Yahoo Finance (yfinance) so the backtest is fully
reproducible without a running TWS/IB Gateway.
"""
from __future__ import annotations

import os
from datetime import datetime
from typing import Tuple

import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "data")
os.makedirs(DATA_DIR, exist_ok=True)


def _ibkr_fetch(symbol: str, duration: str, bar_size: str) -> pd.DataFrame:
    """Fetch via IBKR using the course `sb` helper.  Requires a live TWS/IB
    Gateway session.  Code path mirrors the template provided in the brief.
    """
    import sb  # type: ignore  # provided by the course harness

    contract = sb.Contract({
        "symbol": symbol,
        "secType": "STK",
        "exchange": "SMART",
        "currency": "USD",
    })
    df = sb.fetch_historical_data(
        contract=contract,
        endDateTime="",
        durationStr=duration,
        barSizeSetting=bar_size,
        whatToShow="TRADES",
        useRTH=1,
    )
    df = df.rename(columns=str.lower)
    df.index = pd.to_datetime(df["date"]) if "date" in df.columns else pd.to_datetime(df.index)
    return df[["open", "high", "low", "close", "volume"]].astype(float)


def _yfinance_fetch(symbol: str, period: str = "5y", interval: str = "1d") -> pd.DataFrame:
    import yfinance as yf
    df = yf.download(symbol, period=period, interval=interval, auto_adjust=True, progress=False)
    if df.empty:
        raise RuntimeError(f"no data returned for {symbol}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0].lower() for c in df.columns]
    else:
        df.columns = [c.lower() for c in df.columns]
    return df[["open", "high", "low", "close", "volume"]].astype(float)


def load_prices(symbol: str, period: str = "5y", interval: str = "1d",
                use_ibkr: bool = False) -> pd.DataFrame:
    """Load prices with on-disk cache.  `period` is passed to yfinance; IBKR
    path translates it to a durationStr.
    """
    cache = os.path.join(DATA_DIR, f"{symbol}_{period}_{interval}.csv")
    if os.path.exists(cache):
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    if use_ibkr:
        duration_map = {"5y": "5 Y", "1y": "1 Y", "2y": "2 Y"}
        bar_map = {"1d": "1 day", "1h": "1 hour"}
        df = _ibkr_fetch(symbol, duration_map.get(period, "5 Y"), bar_map.get(interval, "1 day"))
    else:
        df = _yfinance_fetch(symbol, period=period, interval=interval)

    df.to_csv(cache)
    return df


def load_pair(sym_a: str, sym_b: str, period: str = "5y") -> pd.DataFrame:
    """Return a DataFrame with aligned close prices for both tickers."""
    a = load_prices(sym_a, period=period)
    b = load_prices(sym_b, period=period)
    df = pd.concat([a["close"].rename(sym_a), b["close"].rename(sym_b)], axis=1)
    df = df.dropna()
    return df


if __name__ == "__main__":
    df = load_pair("MA", "V", period="5y")
    print(df.head())
    print(f"{len(df)} rows — from {df.index[0].date()} to {df.index[-1].date()}")
