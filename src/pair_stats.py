"""Statistical validation of a candidate pair before backtesting.

Produces:
  * Engle-Granger cointegration p-value
  * OLS hedge ratio & ADF on residuals
  * Half-life of mean reversion via OU process fit
  * Correlation of log returns
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint


def ols_hedge_ratio(y: pd.Series, x: pd.Series) -> tuple[float, float]:
    """Return (alpha, beta) from y = alpha + beta*x + eps."""
    X = sm.add_constant(x.values)
    model = sm.OLS(y.values, X).fit()
    return float(model.params[0]), float(model.params[1])


def half_life(spread: pd.Series) -> float:
    """OU half-life: regress Δs_t on s_{t-1}.  ln(2) / -theta."""
    s = spread.dropna()
    lag = s.shift(1).dropna()
    delta = s.diff().dropna()
    lag, delta = lag.align(delta, join="inner")
    X = sm.add_constant(lag.values)
    res = sm.OLS(delta.values, X).fit()
    theta = res.params[1]
    if theta >= 0:
        return float("inf")
    return float(np.log(2) / -theta)


def pair_report(df: pd.DataFrame, y_col: str, x_col: str) -> dict:
    y, x = df[y_col], df[x_col]
    alpha, beta = ols_hedge_ratio(y, x)
    spread = y - beta * x - alpha
    adf_stat, adf_p, *_ = adfuller(spread.dropna(), maxlag=1, autolag=None)
    _, coint_p, _ = coint(y, x)
    hl = half_life(spread)
    corr = np.corrcoef(np.log(y).diff().dropna(), np.log(x).diff().dropna())[0, 1]
    return {
        "y": y_col,
        "x": x_col,
        "alpha": alpha,
        "beta": beta,
        "engle_granger_p": float(coint_p),
        "adf_spread_p": float(adf_p),
        "half_life_days": hl,
        "logret_corr": float(corr),
        "n_obs": len(df),
    }


if __name__ == "__main__":
    from data_loader import load_pair
    df = load_pair("MA", "V", period="5y")
    print(pair_report(df, "MA", "V"))
