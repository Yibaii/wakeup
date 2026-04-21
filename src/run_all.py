"""End-to-end pipeline: data → Kalman → backtest → metrics → charts → website.

Run with:  python src/run_all.py
"""
from __future__ import annotations

import json
import os

import pandas as pd

from data_loader import load_pair
from pair_stats import pair_report
from kalman import kalman_hedge
from backtest import run_backtest, BacktestConfig
from metrics import compute_metrics
import visualize as viz


Y, X = "MA", "V"
PERIOD = "5y"
CAPITAL = 10_000.0

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    print(f"[1/6] Loading prices for {Y} and {X}…")
    prices = load_pair(Y, X, period=PERIOD)
    print(f"      {len(prices)} rows, {prices.index[0].date()} → {prices.index[-1].date()}")

    print("[2/6] Running pair diagnostics…")
    report = pair_report(prices, Y, X)
    with open(os.path.join(OUT_DIR, "pair_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"      Engle-Granger p = {report['engle_granger_p']:.4f}")
    print(f"      Half-life       = {report['half_life_days']:.1f} days")
    print(f"      Static β (OLS)  = {report['beta']:.4f}")

    print("[3/6] Running Kalman filter…")
    kf = kalman_hedge(prices[Y], prices[X])

    print("[4/6] Running backtest…")
    cfg = BacktestConfig(entry_z=2.0, exit_z=0.0, stop_z=3.5,
                         max_hold_days=20, warmup=100,
                         capital_per_trade=CAPITAL,
                         commission_per_share=0.005, slippage_bps=1.0)
    bt = run_backtest(prices, kf, Y, X, cfg)
    bt["blotter"].to_csv(os.path.join(OUT_DIR, "blotter.csv"), index=False)
    bt["ledger"].to_csv(os.path.join(OUT_DIR, "ledger.csv"), index=False)
    bt["equity"].to_csv(os.path.join(OUT_DIR, "equity.csv"))

    print(f"      {len(bt['ledger'])} trades → {bt['ledger']['fate'].value_counts().to_dict()}")

    print("[5/6] Computing metrics…")
    m = compute_metrics(bt["equity"], bt["ledger"], capital_base=CAPITAL)
    dd = m.pop("drawdown_series")

    # Flatten for JSON (Timestamp index → dict of str)
    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump(m, f, indent=2)
    print(f"      Sharpe={m['sharpe_ratio']}, Total P&L=${m['total_return_dollars']:,.0f}")

    print("[6/6] Rendering charts…")
    viz.plot_prices(prices, Y, X)
    viz.plot_beta(kf.beta, report["beta"])
    viz.plot_zscore(kf.z, cfg.entry_z, cfg.stop_z, bt["ledger"])
    viz.plot_equity(bt["equity"])
    viz.plot_drawdown(dd)
    viz.plot_trade_pnl_hist(bt["ledger"])
    viz.plot_fate_pie(bt["ledger"])
    viz.plot_hold_time(bt["ledger"])
    viz.plot_rolling_sharpe(bt["equity"])
    print("      Charts → website/charts/")

    # Build the website (import only after data exists so Jinja-free templating works)
    from build_site import build_site
    build_site(prices=prices, report=report, cfg=cfg, metrics=m,
               blotter=bt["blotter"], ledger=bt["ledger"])
    print("Website → website/index.html")


if __name__ == "__main__":
    main()
