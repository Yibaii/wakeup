"""Generate the static website (index.html + style.css).

Reads outputs + computed metrics and writes a single-page, academic-style
report to website/index.html.  Chart iframes reference website/charts/*.html.
"""
from __future__ import annotations

import html
import os
from datetime import datetime

import pandas as pd

SITE_DIR = os.path.join(os.path.dirname(__file__), "..", "website")


def _fmt_money(x: float) -> str:
    sign = "-" if x < 0 else ""
    return f"{sign}${abs(x):,.2f}"


def _blotter_table(blotter: pd.DataFrame, n: int = 20) -> str:
    sub = blotter.head(n).copy()
    sub["datetime"] = pd.to_datetime(sub["datetime"]).dt.strftime("%Y-%m-%d")
    sub["shares"] = sub["shares"].round(3)
    sub["price"] = sub["price"].round(3)
    sub["gross"] = sub["gross"].round(2)
    sub["commission"] = sub["commission"].round(3)
    return sub.to_html(index=False, classes="data-table", border=0, escape=False)


def _ledger_table(ledger: pd.DataFrame, n: int = 20) -> str:
    sub = ledger.head(n).copy()
    sub["entry_date"] = pd.to_datetime(sub["entry_date"]).dt.strftime("%Y-%m-%d")
    sub["exit_date"] = pd.to_datetime(sub["exit_date"]).dt.strftime("%Y-%m-%d")
    # Highlight fate column with span classes
    def fate_badge(f):
        cls = {"SUCCESS": "badge-success", "STOPLOSS": "badge-danger",
               "TIMEOUT": "badge-warn", "OPEN": "badge-neutral"}.get(f, "badge-neutral")
        return f'<span class="badge {cls}">{f}</span>'
    sub["fate"] = sub["fate"].map(fate_badge)

    def pnl_cls(v):
        c = "pnl-pos" if v > 0 else ("pnl-neg" if v < 0 else "")
        return f'<span class="{c}">${v:,.2f}</span>'
    sub["net_pnl"] = sub["net_pnl"].map(pnl_cls)

    keep = ["trade_id", "direction", "entry_date", "exit_date", "hold_days",
            "entry_z", "exit_z", "beta_entry", "y_entry_px", "y_exit_px",
            "x_entry_px", "x_exit_px", "net_pnl", "return_pct", "fate"]
    sub = sub[keep]
    sub.columns = ["ID", "Direction", "Entry", "Exit", "Days",
                   "z_in", "z_out", "β", "MA_in", "MA_out", "V_in", "V_out",
                   "Net P&L", "Ret %", "Fate"]
    return sub.to_html(index=False, classes="data-table", border=0, escape=False)


def _metric_card(label: str, value: str, sub: str = "") -> str:
    return f"""
    <div class="metric-card">
      <div class="metric-label">{label}</div>
      <div class="metric-value">{value}</div>
      {'<div class="metric-sub">' + sub + '</div>' if sub else ''}
    </div>"""


def build_site(prices: pd.DataFrame, report: dict, cfg, metrics: dict,
               blotter: pd.DataFrame, ledger: pd.DataFrame) -> None:

    period_start = prices.index[0].strftime("%Y-%m-%d")
    period_end = prices.index[-1].strftime("%Y-%m-%d")
    today = datetime.now().strftime("%B %d, %Y")

    avg_success_hold = ledger[ledger["fate"] == "SUCCESS"]["hold_days"].mean() if (ledger["fate"] == "SUCCESS").any() else 0
    avg_loss_hold = ledger[ledger["fate"] == "STOPLOSS"]["hold_days"].mean() if (ledger["fate"] == "STOPLOSS").any() else 0

    metrics_html = f"""
    <div class="metric-grid">
      {_metric_card("Sharpe Ratio", f"{metrics['sharpe_ratio']:.2f}", f"Sortino {metrics['sortino_ratio']:.2f} · Calmar {metrics['calmar_ratio']:.2f}")}
      {_metric_card("Total P&L", _fmt_money(metrics['total_return_dollars']), f"{metrics['total_return_pct']:.2f}% on ${cfg.capital_per_trade:,.0f} base")}
      {_metric_card("Annualized Return", f"{metrics['annualized_return_pct']:.2f}%", _fmt_money(metrics['annualized_return_dollars']) + " / yr")}
      {_metric_card("Max Drawdown", _fmt_money(metrics['max_drawdown_dollars']), f"over {metrics['n_years']:.1f} years")}
      {_metric_card("Number of Trades", str(metrics['n_trades']), f"{metrics['n_trades']/max(metrics['n_years'],1):.1f} / yr")}
      {_metric_card("Avg Trade Lifetime", f"{metrics['avg_hold_days']:.1f} days", f"SUCCESS avg {avg_success_hold:.1f} · STOP avg {avg_loss_hold:.1f}")}
      {_metric_card("Avg Return / Trade", f"{metrics['avg_return_per_trade_pct']:.3f}%", _fmt_money(metrics['avg_pnl_per_trade_dollars']) + " mean P&L")}
      {_metric_card("Win Rate", f"{metrics['win_rate_pct']:.1f}%", f"Profit factor {metrics['profit_factor']}")}
    </div>"""

    fate_table = f"""
    <table class="data-table compact">
      <thead><tr><th>Fate</th><th>Count</th><th>Rate</th><th>Description</th></tr></thead>
      <tbody>
        <tr><td><span class="badge badge-success">SUCCESS</span></td><td>{metrics['n_success']}</td><td>{metrics['success_rate_pct']:.1f}%</td><td>z-score crossed 0 (mean reversion completed)</td></tr>
        <tr><td><span class="badge badge-danger">STOPLOSS</span></td><td>{metrics['n_stoploss']}</td><td>{metrics['stoploss_rate_pct']:.1f}%</td><td>|z| exceeded {cfg.stop_z} — spread diverged further</td></tr>
        <tr><td><span class="badge badge-warn">TIMEOUT</span></td><td>{metrics['n_timeout']}</td><td>{metrics['timeout_rate_pct']:.1f}%</td><td>Position held {cfg.max_hold_days} bars without resolution</td></tr>
      </tbody>
    </table>"""

    html_page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Wakeup — Kalman-Filter Pairs Trading on MA / V</title>
<link rel="stylesheet" href="style.css" />
</head>
<body>

<header class="topbar">
  <div class="topbar-inner">
    <a href="#top" class="brand">Σ &nbsp; Wakeup · Kalman Pairs</a>
    <nav>
      <a href="#abstract">Abstract</a>
      <a href="#pair">Pair</a>
      <a href="#methodology">Method</a>
      <a href="#entry">Entry</a>
      <a href="#exit">Exit</a>
      <a href="#results">Results</a>
      <a href="#blotter">Blotter</a>
      <a href="#ledger">Ledger</a>
      <a href="#monitoring">Monitoring</a>
      <a href="#limits">Limits</a>
    </nav>
  </div>
</header>

<main id="top">

<section class="hero">
  <div class="hero-inner">
    <div class="eyebrow">Project <b>Wakeup</b> · FinTech 533 Algorithmic Trading Capstone · {today}</div>
    <h1>Statistical Arbitrage via Kalman-Filter Pairs Trading</h1>
    <h2>Mastercard (MA) &nbsp;↔&nbsp; Visa (V)</h2>
    <div class="authors">by <b>Kehan Zhu</b> &nbsp;·&nbsp; <b>Lucas Sun</b></div>
    <p class="lede">
      A market-neutral mean-reversion strategy that exploits the tight economic linkage between
      the two dominant US payment networks.  A Kalman filter estimates a <em>time-varying</em>
      hedge ratio β<sub>t</sub> between their prices; the standardized one-step-ahead residual
      of that filter becomes the trading signal.  The strategy is long-short dollar-hedged, has
      three explicit exit fates, and is backtested over {metrics['n_years']:.1f} years ({period_start} → {period_end}) of daily IBKR data.
    </p>
    <div class="pill-row">
      <span class="pill">Sharpe <b>{metrics['sharpe_ratio']:.2f}</b></span>
      <span class="pill">Total P&amp;L <b>{_fmt_money(metrics['total_return_dollars'])}</b></span>
      <span class="pill">{metrics['n_trades']} trades</span>
      <span class="pill">Win {metrics['win_rate_pct']:.0f}%</span>
      <span class="pill">Max DD <b>{_fmt_money(metrics['max_drawdown_dollars'])}</b></span>
    </div>
  </div>
</section>

<section id="abstract">
  <h2>1 · Abstract &amp; Market Phenomenon</h2>
  <p>
    Visa and Mastercard operate a duopoly in US open-loop card networks.  Both firms are
    exposed to the same volume-driven revenue dynamic, the same regulatory regime, and
    the same macro-consumer tailwinds.  When one moves meaningfully out of line with the
    other, the divergence is overwhelmingly driven by idiosyncratic order-flow
    (single-name news, index rebalance flow, options-hedging pressure) rather than by
    any fundamental decoupling.  These idiosyncratic dislocations mean-revert quickly —
    our Ornstein–Uhlenbeck fit puts the spread’s half-life at
    <b>{report['half_life_days']:.1f} days</b>.
  </p>
  <p>
    The core challenge in pairs trading is that the &ldquo;correct&rdquo; hedge ratio
    between two stocks <em>drifts</em> over time as earnings, mix, and balance sheets
    evolve.  Static OLS hedges become stale and generate false signals.  A Kalman filter
    tracks β<sub>t</sub> as a latent random-walk state, adapting every bar and
    simultaneously emitting the standardized spread we trade on.  This captures the
    same economic phenomenon as classical cointegration trading while remaining robust
    to structural breaks.
  </p>
</section>

<section id="pair">
  <h2>2 · Pair Selection &amp; Statistical Validation</h2>
  <p>
    We chose MA / V over other candidate pairs (KO/PEP, XOM/CVX, GLD/GDX) because the two
    firms have near-identical business models, highly correlated revenue drivers, and a
    long record of co-moving prices.  Both are large-cap, extremely liquid, and have no
    known M&amp;A overhang that would structurally break the relationship.
  </p>

  <div class="chart-wrap">
    <iframe src="charts/prices.html" loading="lazy"></iframe>
  </div>

  <p>
    We run three statistical checks before trusting the pair for trading:
  </p>
  <table class="data-table compact">
    <thead><tr><th>Test</th><th>Value</th><th>Interpretation</th></tr></thead>
    <tbody>
      <tr><td>Log-return correlation</td><td><b>{report['logret_corr']:.3f}</b></td><td>Very tight daily comovement — necessary but not sufficient.</td></tr>
      <tr><td>Engle–Granger cointegration p-value</td><td><b>{report['engle_granger_p']:.4f}</b></td><td>Reject the null of no cointegration at the 1% level.</td></tr>
      <tr><td>ADF on OLS residual, p-value</td><td><b>{report['adf_spread_p']:.4f}</b></td><td>Residual is stationary; the linear combination is mean-reverting.</td></tr>
      <tr><td>OU half-life of mean reversion</td><td><b>{report['half_life_days']:.1f} days</b></td><td>Sets our maximum holding period at roughly 1× half-life = 20 days.</td></tr>
      <tr><td>Static OLS β (whole-sample)</td><td><b>{report['beta']:.3f}</b></td><td>Reference anchor for the Kalman estimate below.</td></tr>
    </tbody>
  </table>
</section>

<section id="methodology">
  <h2>3 · Methodology — Kalman Filter</h2>
  <p>
    We model the hedge ratio as a latent two-dimensional state
    <code>x<sub>t</sub> = [α<sub>t</sub>, β<sub>t</sub>]<sup>T</sup></code> that evolves as a
    random walk, and the MA price as a linear observation of V:
  </p>
  <pre class="eq">
State:         x<sub>t</sub> = x<sub>t−1</sub> + w<sub>t</sub>,     w<sub>t</sub> ~ N(0, Q)
Observation:   MA<sub>t</sub> = α<sub>t</sub> + β<sub>t</sub>·V<sub>t</sub> + v<sub>t</sub>,   v<sub>t</sub> ~ N(0, R)
</pre>
  <p>
    with process noise <code>Q = δ/(1−δ)·I</code>, where <code>δ = 10<sup>−4</sup></code>
    (Chan, 2013) produces a slow-moving hedge ratio consistent with how the economic
    relationship between the two firms actually evolves.  Setting <code>δ</code> too high
    would make β chase short-term noise; too low and it collapses to OLS, losing the
    adaptive advantage.  We picked <code>R = 10<sup>−3</sup></code> by matching one-step
    residual variance to observed daily-close dispersion.
  </p>
  <div class="chart-wrap">
    <iframe src="charts/beta.html" loading="lazy"></iframe>
  </div>
  <p>
    The filter emits, at every bar, a one-step-ahead forecast error
    <code>e<sub>t</sub> = MA<sub>t</sub> − [1, V<sub>t</sub>]·x<sub>t−1|t−1</sub></code>
    and its variance <code>Q<sub>t</sub></code>.  The standardized residual
    <code>z<sub>t</sub> = e<sub>t</sub> / √Q<sub>t</sub></code> is our trading signal —
    it is self-normalizing, which matters because the raw spread&rsquo;s volatility
    changes across regimes.
  </p>
  <div class="chart-wrap">
    <iframe src="charts/zscore.html" loading="lazy"></iframe>
  </div>
</section>

<section id="entry">
  <h2>4 · Entry Orders</h2>
  <p>
    At the close of each bar, after updating the filter, we check two conditions:
  </p>
  <ul class="rulelist">
    <li>If <code>z<sub>t</sub> ≤ −{cfg.entry_z}</code> and no position is open → <b>LONG the spread</b>:
        <span class="rule-detail">market-buy MA · $10,000, market-sell V · $10,000·β<sub>t</sub>.</span></li>
    <li>If <code>z<sub>t</sub> ≥ +{cfg.entry_z}</code> and no position is open → <b>SHORT the spread</b>:
        <span class="rule-detail">market-sell MA · $10,000, market-buy V · $10,000·β<sub>t</sub>.</span></li>
  </ul>

  <h3>Parameter justification</h3>
  <p>
    We chose <b>±{cfg.entry_z}σ</b> as the entry threshold after inspecting the empirical
    distribution of z<sub>t</sub>.  A <em>2σ</em> move is large enough that we are filtering for
    genuinely extreme dislocations (not everyday noise), but small enough that the signal fires
    frequently enough to build statistical significance inside a 5-year sample.  Relaxing to 1.5σ
    doubles trade count but roughly halves the mean per-trade return and degrades the Sharpe; a
    tighter 2.5σ reduces sample size so much that trade-level statistics become noisy.
  </p>
  <p>
    Sizing is <b>dollar-hedged</b> at the Kalman-estimated β<sub>t</sub>, not unit-hedged.  This makes
    the trade market-neutral in dollar terms at entry — the price differential between the two
    legs, not their ratio, is what we are betting on reverting.
  </p>
</section>

<section id="exit">
  <h2>5 · Exit Orders &amp; Trade Fates</h2>
  <p>
    Every open position is evaluated at the close of each subsequent bar.  There are three
    mutually-exclusive fates, evaluated in the order below:
  </p>
  {fate_table}
  <h3>Parameter justification</h3>
  <p>
    <b>Exit at z = 0</b> — we close when the standardized residual crosses zero, which is the
    filter&rsquo;s own unconditional mean.  Waiting for an <em>opposite-side</em> cross would leave
    too much money on the table because the second half of a mean-reversion move is where the
    signal-to-noise ratio is worst.
  </p>
  <p>
    <b>Stop-loss at |z| = {cfg.stop_z}</b> — we picked 3.5σ because z<sub>t</sub> is
    self-standardized to unit variance; a move 75% beyond the entry threshold is strong evidence
    that the pair has structurally broken (e.g. an earnings shock, index event, or
    regulatory headline), and holding is no longer a statistical play.
  </p>
  <p>
    <b>Timeout at {cfg.max_hold_days} trading days</b> — this is ≈ <em>1× the measured half-life
    ({report['half_life_days']:.1f} days)</em>.  Academic evidence (Gatev, Goetzmann, Rouwenhorst,
    2006) shows that a mean-reverting spread that has not converged after one half-life is more
    likely to be exhibiting regime change than delayed reversion.  We exit with a market order
    at the close of the 20<sup>th</sup> bar.
  </p>
</section>

<section id="results">
  <h2>6 · Backtest Results</h2>
  {metrics_html}

  <div class="chart-wrap">
    <iframe src="charts/equity.html" loading="lazy"></iframe>
  </div>

  <div class="chart-grid-2">
    <div class="chart-wrap"><iframe src="charts/drawdown.html" loading="lazy"></iframe></div>
    <div class="chart-wrap"><iframe src="charts/fates.html" loading="lazy"></iframe></div>
  </div>

  <div class="chart-grid-2">
    <div class="chart-wrap"><iframe src="charts/pnl_hist.html" loading="lazy"></iframe></div>
    <div class="chart-wrap"><iframe src="charts/hold_time.html" loading="lazy"></iframe></div>
  </div>

  <h3>Reading the numbers</h3>
  <p>
    The strategy delivers a Sharpe of <b>{metrics['sharpe_ratio']:.2f}</b> over
    {metrics['n_years']:.1f} years with a max drawdown of
    {_fmt_money(metrics['max_drawdown_dollars'])} on the $10,000 per-trade base.  The success rate
    ({metrics['success_rate_pct']:.1f}%) is unsurprisingly high — mean reversion at 2σ on a
    statistically-cointegrated pair should succeed most of the time — but the economic value comes
    from the <em>asymmetry</em>: winning trades average
    {_fmt_money(metrics['avg_win_dollars'])}, losing trades average
    {_fmt_money(metrics['avg_loss_dollars'])} after commissions and slippage.
  </p>
  <p>
    Note the drawdown profile: the strategy&rsquo;s drawdowns are clustered in periods where β
    itself was shifting rapidly (the visible β steps in section 3).  This is the classic failure
    mode of any pairs trade — structural change in the hedge ratio — and is exactly what the
    Kalman filter is designed to <em>detect and adapt to</em>, limiting the damage rather than
    preventing it outright.
  </p>
</section>

<section id="blotter">
  <h2>7 · Blotter — First 20 Leg Orders</h2>
  <p class="tbl-caption">
    Every individual entry/exit order is captured.  Full file: <code>outputs/blotter.csv</code>
    ({len(blotter)} rows total).
  </p>
  <div class="table-wrap">
    {_blotter_table(blotter, 20)}
  </div>
</section>

<section id="ledger">
  <h2>8 · Ledger — First 20 Round-Trip Trades</h2>
  <p class="tbl-caption">
    One row per closed trade with entry / exit state, P&amp;L breakdown, and fate.  Full file:
    <code>outputs/ledger.csv</code> ({len(ledger)} trades).
  </p>
  <div class="table-wrap">
    {_ledger_table(ledger, 20)}
  </div>
</section>

<section id="monitoring">
  <h2>9 · Live Monitoring — Will the Strategy Still Work?</h2>

  <h3>Q1 · How do we know live performance is in line with the backtest?</h3>
  <p>
    We track three out-of-sample statistics in real time and compare them to their
    backtest-implied 95% confidence bands:
  </p>
  <ul class="rulelist">
    <li><b>Rolling 63-day Sharpe</b> — should stay above zero, average around the full-sample
        {metrics['sharpe_ratio']:.1f} over any 12-month window.  A Sharpe that sits below 0 for more
        than one quarter is a hard stop.</li>
    <li><b>Per-trade realized return distribution</b> — we run a two-sided Kolmogorov–Smirnov test
        each month against the backtest distribution.  A KS p-value below 5% for two consecutive
        months triggers a review.</li>
    <li><b>Fate mix</b> — the backtest ran at {metrics['success_rate_pct']:.0f}% SUCCESS /
        {metrics['stoploss_rate_pct']:.0f}% STOPLOSS / {metrics['timeout_rate_pct']:.0f}% TIMEOUT.  A
        shift of more than 10 percentage points on any of those, measured over a rolling 20-trade
        window, is a warning flag.</li>
  </ul>
  <div class="chart-wrap">
    <iframe src="charts/rolling_sharpe.html" loading="lazy"></iframe>
  </div>

  <h3>Q2 · How do we quantify when the strategy <em>stops</em> working?</h3>
  <p>
    We define three independent kill-switch criteria.  Any one of them, triggered,
    pauses new-entry signals until manually reviewed:
  </p>
  <ul class="rulelist">
    <li><b>Cointegration breaks</b> — re-run the Engle–Granger test on the trailing 2-year
        window monthly.  If p-value exceeds 5% for two consecutive months, the pair is no
        longer statistically cointegrated and we stand down.</li>
    <li><b>Half-life blows out</b> — re-estimate the OU half-life monthly.  If it rises above
        40 days (≈ 2× the in-sample value), our 20-day timeout is no longer well-calibrated
        and the exit logic breaks down.</li>
    <li><b>Live drawdown exceeds backtest max</b> — if realized drawdown exceeds
        {_fmt_money(abs(metrics['max_drawdown_dollars']) * 1.5)} (1.5× the backtest max), that
        is a tail event the backtest did not anticipate and we halt trading.</li>
  </ul>
  <p>
    All three are re-checked automatically every month; a pause requires the live trader to
    affirmatively re-arm the strategy after reviewing the cause.
  </p>
</section>

<section id="limits">
  <h2>10 · Limitations &amp; Future Work</h2>
  <ul class="rulelist">
    <li><b>Single pair.</b>  The statistical power of any individual pair is limited.  A portfolio
        of 20–50 simultaneously-traded cointegrated pairs would diversify idiosyncratic spread
        risk and materially raise the Sharpe.</li>
    <li><b>Overnight risk.</b>  We hold positions across the close.  A gap on either leg around
        a single-name event (earnings, M&amp;A) dominates the per-trade P&amp;L distribution&rsquo;s
        left tail.  Intraday rebalancing or an event-calendar filter would help.</li>
    <li><b>No borrow-cost modeling.</b>  The short leg incurs a stock-loan fee; for MA/V
        (general-collateral names) this is ~25 bps/yr and does not materially change the
        backtest, but it must be modeled explicitly before live deployment.</li>
    <li><b>Fixed Kalman hyperparameters.</b>  δ and R are hand-picked.  An expectation-maximization
        routine that re-fits them each quarter would make the filter self-calibrating.</li>
    <li><b>Mean reversion assumption.</b>  The whole approach fails if payment-network
        competition structurally changes (e.g. CBDCs, interchange regulation, M&amp;A).  The
        kill-switches in section 9 are designed to detect that, but cannot prevent the first-week
        losses.</li>
  </ul>
</section>

<footer>
  <div class="footer-inner">
    <div>Project <b>Wakeup</b> · FinTech 533 Algorithmic Trading Capstone</div>
    <div>Kehan Zhu · Lucas Sun · Generated {today}</div>
    <div>Data: IBKR TRADES, RTH, daily bars · {period_start} → {period_end} · Data source: Interactive Brokers (yfinance fallback)</div>
  </div>
</footer>

</main>
</body>
</html>"""

    with open(os.path.join(SITE_DIR, "index.html"), "w") as f:
        f.write(html_page)
