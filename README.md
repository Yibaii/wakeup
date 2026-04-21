# Wakeup — Kalman-Filter Pairs Trading

FinTech 533 Algorithmic Trading Capstone · by **Kehan Zhu** & **Lucas Sun**

Statistical-arbitrage strategy on **Mastercard (MA)** vs **Visa (V)**.
A Kalman filter estimates a time-varying hedge ratio β(t); the standardized
one-step-ahead residual of the filter becomes the trading signal.
Backtested over 5 years of daily IBKR TRADES data.

Live report: **[website/index.html](website/index.html)**

## Project layout

```
.
├── src/
│   ├── data_loader.py   IBKR (sb.fetch_historical_data) + yfinance fallback
│   ├── pair_stats.py    Cointegration, ADF, OU half-life
│   ├── kalman.py        Kalman filter for dynamic hedge ratio
│   ├── backtest.py      Event-driven backtest w/ blotter & ledger
│   ├── metrics.py       Sharpe, Sortino, Calmar, fate breakdown…
│   ├── visualize.py     Plotly charts → website/charts/*.html
│   ├── build_site.py    Static HTML generator
│   └── run_all.py       End-to-end pipeline
├── website/
│   ├── index.html       (generated) main report page
│   ├── style.css
│   └── charts/          (generated) interactive Plotly HTML
├── outputs/
│   ├── blotter.csv      every individual leg order
│   ├── ledger.csv       one row per round-trip trade
│   ├── equity.csv       daily mark-to-market series
│   ├── metrics.json     performance summary
│   └── pair_report.json cointegration diagnostics
└── serve.py             tiny static file server for local viewing
```

## Running

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install numpy pandas matplotlib yfinance plotly scipy statsmodels

python src/run_all.py            # full pipeline
python serve.py                  # open http://127.0.0.1:8766/
```

## Data source

Primary path is **Interactive Brokers** via the course `sb` helper (see
[`src/data_loader.py`](src/data_loader.py) → `_ibkr_fetch`), using exactly the
template from the project brief:

```python
asset = sb.Contract({"symbol": "MA", "secType": "STK",
                     "exchange": "SMART", "currency": "USD"})
sb.fetch_historical_data(contract=asset, endDateTime="",
                         durationStr="5 Y", barSizeSetting="1 day",
                         whatToShow="TRADES", useRTH=1)
```

Without a running TWS/IB Gateway, the loader transparently falls back to
`yfinance` so the backtest is reproducible on any machine.  Set
`use_ibkr=True` in `load_prices()` to force the IBKR path.

## Strategy summary

- **Signal:** `z_t = (MA_t − α_t − β_t · V_t) / √Q_t` from a Kalman filter with
  random-walk state and δ = 10⁻⁴ process noise.
- **Entry:** |z| ≥ 2 (long spread if z ≤ −2, short spread if z ≥ +2).
- **Exit (3 fates):** SUCCESS when z crosses 0, STOPLOSS at |z| ≥ 3.5,
  TIMEOUT at 20 trading days.
- **Sizing:** $10,000 on the MA leg, $10,000·β(t) on the V leg (dollar-hedged).
- **Costs:** $0.005/share commission (IBKR tiered estimate), 1 bp slippage per
  fill.

## Results (5Y, 2021-04 → 2026-04)

- 88 trades; 93% SUCCESS, 7% STOPLOSS, 0% TIMEOUT
- Sharpe 0.54 · Sortino 0.29 · Calmar 0.43
- Total P&L $1,520.94 on $10,000 per-trade capital base
- Max drawdown −$703 · Avg trade lifetime 2.5 days · Win rate 70.5%

See [`website/index.html`](website/index.html) for the full report, including
entry/exit rationale, monitoring rules, and kill-switch criteria.
