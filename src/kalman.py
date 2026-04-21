"""Kalman filter for a time-varying hedge ratio.

State vector: x_t = [alpha_t, beta_t]^T  (random walk)
Observation:  y_t = [1, price_x_t] @ x_t + v_t,   v_t ~ N(0, R)
State noise:  w_t ~ N(0, Q)   with Q = delta / (1 - delta) * I  (Harvey, 1989)

This gives us, at every timestep:
  * filtered alpha_t, beta_t
  * one-step-ahead forecast error e_t = y_t - y_hat_t
  * forecast variance Q_t  →  standardized residual z_t = e_t / sqrt(Q_t)

The standardized residual is what the trading rules key off of.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class KalmanResult:
    alpha: pd.Series
    beta: pd.Series
    forecast_error: pd.Series  # e_t  (also called spread innovation)
    forecast_var: pd.Series    # Q_t
    z: pd.Series               # standardized residual


def kalman_hedge(y: pd.Series, x: pd.Series,
                 delta: float = 1e-4,
                 r: float = 1e-3) -> KalmanResult:
    """Run Kalman filter.

    Parameters
    ----------
    delta : transition-noise scale.  Smaller = smoother beta (more like OLS),
            larger = beta tracks faster.  1e-4 is the Chan (2013) default for
            daily pairs trading — slow-moving hedge ratio.
    r     : observation-noise variance.  Chosen so one-step errors are
            O(price units^2).  1e-3 works for liquid large-caps.
    """
    idx = y.index
    y_arr = y.values.astype(float)
    x_arr = x.values.astype(float)
    n = len(y_arr)

    # State: [alpha, beta]
    state = np.zeros(2)
    P = np.zeros((2, 2))                          # state covariance
    W = delta / (1.0 - delta) * np.eye(2)          # process-noise covariance

    alpha_out = np.zeros(n)
    beta_out = np.zeros(n)
    e_out = np.zeros(n)
    q_out = np.zeros(n)
    z_out = np.zeros(n)

    for t in range(n):
        # Predict (random walk → state stays, covariance grows)
        P_pred = P + W

        # Observation matrix for this step
        H = np.array([1.0, x_arr[t]])

        # Forecast
        y_hat = H @ state
        e = y_arr[t] - y_hat
        q = H @ P_pred @ H + r

        # Kalman gain
        K = (P_pred @ H) / q

        # Update
        state = state + K * e
        P = P_pred - np.outer(K, H) @ P_pred

        alpha_out[t] = state[0]
        beta_out[t] = state[1]
        e_out[t] = e
        q_out[t] = q
        z_out[t] = e / np.sqrt(q)

    return KalmanResult(
        alpha=pd.Series(alpha_out, index=idx, name="alpha"),
        beta=pd.Series(beta_out, index=idx, name="beta"),
        forecast_error=pd.Series(e_out, index=idx, name="e"),
        forecast_var=pd.Series(q_out, index=idx, name="Q"),
        z=pd.Series(z_out, index=idx, name="z"),
    )


if __name__ == "__main__":
    from data_loader import load_pair
    df = load_pair("MA", "V", period="5y")
    res = kalman_hedge(df["MA"], df["V"])
    print("beta range:", res.beta.min(), "->", res.beta.max())
    print("z stats:\n", res.z.iloc[100:].describe())
