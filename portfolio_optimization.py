"""
Modern Portfolio Theory (MPT) — Portfolio Optimization
=======================================================
Analyzes and optimizes a portfolio of technology stocks (AAPL, GOOG, AMZN, NVDA)
using Monte Carlo simulation and mathematical optimization (scipy).

Flow:
  1. Fetch historical adjusted-close prices via yfinance
  2. Compute daily log returns, annualized return & volatility, correlation
  3. Simulate 50,000 random portfolios (Monte Carlo)
  4. Optimize for Maximum Sharpe Ratio and Minimum Volatility portfolios
  5. Visualize the efficient frontier and key portfolios
"""

import datetime as dt
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.optimize as sco
import yfinance as yf

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
TICKERS = ["AAPL", "GOOG", "AMZN", "NVDA"]
START_DATE = "2020-01-01"
END_DATE = dt.date.today().isoformat()
RISK_FREE_RATE = 0.05          # annualized risk-free rate (5 %)
NUM_PORTFOLIOS = 50_000        # Monte Carlo simulations
TRADING_DAYS = 252             # trading days per year

np.random.seed(42)


# ──────────────────────────────────────────────
# 1. Fetch Stock Data
# ──────────────────────────────────────────────
def fetch_stock_data(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download adjusted-close prices from Yahoo Finance."""
    print(f"\n📥  Fetching data for {', '.join(tickers)}  ({start} → {end}) …")
    data = yf.download(tickers, start=start, end=end, auto_adjust=True)["Close"]
    data.dropna(inplace=True)
    # Flatten MultiIndex columns if present
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(-1)
    print(f"    ✔ {len(data)} trading days retrieved.\n")
    return data


# ──────────────────────────────────────────────
# 2. Compute Returns & Statistics
# ──────────────────────────────────────────────
def compute_statistics(prices: pd.DataFrame):
    """Return daily log returns, annualized stats, and the covariance matrix."""
    log_returns = np.log(prices / prices.shift(1)).dropna()

    annual_returns = log_returns.mean() * TRADING_DAYS
    annual_cov = log_returns.cov() * TRADING_DAYS

    print("═" * 60)
    print("  INDIVIDUAL STOCK STATISTICS (annualized)")
    print("═" * 60)
    stats = pd.DataFrame({
        "Ann. Return (%)": (annual_returns * 100).round(2),
        "Ann. Volatility (%)": (log_returns.std() * np.sqrt(TRADING_DAYS) * 100).round(2),
    })
    print(stats.to_string())
    print()

    print("  CORRELATION MATRIX")
    print("─" * 40)
    print(log_returns.corr().round(3).to_string())
    print()

    return log_returns, annual_returns, annual_cov


# ──────────────────────────────────────────────
# 3. Portfolio Performance Helpers
# ──────────────────────────────────────────────
def portfolio_performance(weights, mean_returns, cov_matrix):
    """Return (annualized return, annualized volatility, Sharpe ratio)."""
    ret = np.dot(weights, mean_returns)
    vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    sharpe = (ret - RISK_FREE_RATE) / vol
    return ret, vol, sharpe


# ──────────────────────────────────────────────
# 4. Monte Carlo Simulation
# ──────────────────────────────────────────────
def simulate_portfolios(num_portfolios, mean_returns, cov_matrix, num_assets):
    """Generate random portfolios and record return / risk / Sharpe / weights."""
    results = np.zeros((3, num_portfolios))       # return, vol, sharpe
    weights_record = np.zeros((num_portfolios, num_assets))

    for i in range(num_portfolios):
        w = np.random.random(num_assets)
        w /= w.sum()
        weights_record[i, :] = w
        ret, vol, sharpe = portfolio_performance(w, mean_returns, cov_matrix)
        results[0, i] = ret
        results[1, i] = vol
        results[2, i] = sharpe

    return results, weights_record


# ──────────────────────────────────────────────
# 5. Mathematical Optimization (scipy)
# ──────────────────────────────────────────────
def neg_sharpe(weights, mean_returns, cov_matrix):
    return -portfolio_performance(weights, mean_returns, cov_matrix)[2]


def portfolio_volatility(weights, mean_returns, cov_matrix):
    return portfolio_performance(weights, mean_returns, cov_matrix)[1]


def optimize_portfolio(mean_returns, cov_matrix, num_assets):
    """Find the Max-Sharpe and Min-Volatility portfolios analytically."""
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1}
    bounds = tuple((0.0, 1.0) for _ in range(num_assets))
    init = np.array(num_assets * [1.0 / num_assets])

    # ── Max Sharpe ──
    opt_sharpe = sco.minimize(
        neg_sharpe, init, args=(mean_returns, cov_matrix),
        method="SLSQP", bounds=bounds, constraints=constraints,
    )
    # ── Min Volatility ──
    opt_vol = sco.minimize(
        portfolio_volatility, init, args=(mean_returns, cov_matrix),
        method="SLSQP", bounds=bounds, constraints=constraints,
    )
    return opt_sharpe, opt_vol


# ──────────────────────────────────────────────
# 6. Efficient Frontier
# ──────────────────────────────────────────────
def compute_efficient_frontier(mean_returns, cov_matrix, num_assets,
                               ret_range):
    """For each target return compute the minimum-volatility portfolio."""
    efficient_vols = []
    for target in ret_range:
        cons = (
            {"type": "eq", "fun": lambda w: np.sum(w) - 1},
            {"type": "eq", "fun": lambda w: portfolio_performance(
                w, mean_returns, cov_matrix)[0] - target},
        )
        bounds = tuple((0.0, 1.0) for _ in range(num_assets))
        init = np.array(num_assets * [1.0 / num_assets])
        result = sco.minimize(
            portfolio_volatility, init, args=(mean_returns, cov_matrix),
            method="SLSQP", bounds=bounds, constraints=cons,
        )
        efficient_vols.append(result.fun)
    return efficient_vols


# ──────────────────────────────────────────────
# 7. Visualization
# ──────────────────────────────────────────────
def plot_results(results, weights_record, tickers,
                 max_sharpe_ret, max_sharpe_vol,
                 min_vol_ret, min_vol_vol,
                 ret_range, efficient_vols):
    """Produce the efficient-frontier scatter plot and a weight bar chart."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # ── Scatter: simulated portfolios + efficient frontier ──
    ax = axes[0]
    sc = ax.scatter(
        results[1, :] * 100, results[0, :] * 100,
        c=results[2, :], cmap="viridis", marker="o", s=4, alpha=0.5,
    )
    ax.scatter(max_sharpe_vol * 100, max_sharpe_ret * 100,
               marker="*", color="red", s=400, zorder=5,
               label="Max Sharpe Ratio")
    ax.scatter(min_vol_vol * 100, min_vol_ret * 100,
               marker="*", color="blue", s=400, zorder=5,
               label="Min Volatility")
    ax.plot([v * 100 for v in efficient_vols],
            [r * 100 for r in ret_range],
            linestyle="--", color="black", linewidth=2,
            label="Efficient Frontier")
    ax.set_title("Efficient Frontier — Monte Carlo Simulation", fontsize=14)
    ax.set_xlabel("Annualized Volatility (%)", fontsize=12)
    ax.set_ylabel("Annualized Return (%)", fontsize=12)
    ax.legend(fontsize=10)
    fig.colorbar(sc, ax=ax, label="Sharpe Ratio")

    # ── Bar chart: optimal portfolio weights ──
    ax2 = axes[1]
    idx_sharpe = np.argmax(results[2])
    idx_minvol = np.argmin(results[1])
    x = np.arange(len(tickers))
    width = 0.35
    ax2.bar(x - width / 2,
            weights_record[idx_sharpe] * 100, width,
            label="Max Sharpe", color="red", alpha=0.7)
    ax2.bar(x + width / 2,
            weights_record[idx_minvol] * 100, width,
            label="Min Volatility", color="blue", alpha=0.7)
    ax2.set_ylabel("Weight (%)", fontsize=12)
    ax2.set_title("Optimal Portfolio Weights", fontsize=14)
    ax2.set_xticks(x)
    ax2.set_xticklabels(tickers, fontsize=12)
    ax2.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig("efficient_frontier.png", dpi=150)
    print("📊  Chart saved → efficient_frontier.png")
    plt.show()


# ──────────────────────────────────────────────
# 8. Pretty-print optimized portfolios
# ──────────────────────────────────────────────
def print_optimal(label, weights, mean_returns, cov_matrix, tickers):
    ret, vol, sharpe = portfolio_performance(weights, mean_returns, cov_matrix)
    print(f"\n{'═' * 60}")
    print(f"  {label}")
    print(f"{'═' * 60}")
    print(f"  Expected Annual Return : {ret * 100:8.2f} %")
    print(f"  Annual Volatility      : {vol * 100:8.2f} %")
    print(f"  Sharpe Ratio           : {sharpe:8.4f}")
    print(f"  {'─' * 40}")
    for t, w in zip(tickers, weights):
        bar = "█" * int(w * 40)
        print(f"    {t:6s}  {w * 100:6.2f} %  {bar}")
    print()


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main():
    # 1. Data
    prices = fetch_stock_data(TICKERS, START_DATE, END_DATE)

    # 2. Statistics
    log_returns, annual_returns, annual_cov = compute_statistics(prices)

    num_assets = len(TICKERS)

    # 3. Monte Carlo simulation
    print(f"🎲  Simulating {NUM_PORTFOLIOS:,} random portfolios …")
    results, weights_record = simulate_portfolios(
        NUM_PORTFOLIOS, annual_returns.values, annual_cov.values, num_assets,
    )
    print("    ✔ Simulation complete.\n")

    # 4. Mathematical optimization
    print("🔧  Running constrained optimization …")
    opt_sharpe, opt_min_vol = optimize_portfolio(
        annual_returns.values, annual_cov.values, num_assets,
    )

    ws = opt_sharpe.x
    wv = opt_min_vol.x

    print_optimal("MAX SHARPE RATIO PORTFOLIO", ws,
                  annual_returns.values, annual_cov.values, TICKERS)
    print_optimal("MINIMUM VOLATILITY PORTFOLIO", wv,
                  annual_returns.values, annual_cov.values, TICKERS)

    # 5. Efficient frontier curve
    ms_ret = portfolio_performance(ws, annual_returns.values, annual_cov.values)[0]
    mv_ret = portfolio_performance(wv, annual_returns.values, annual_cov.values)[0]
    ret_range = np.linspace(mv_ret, ms_ret, 100)
    efficient_vols = compute_efficient_frontier(
        annual_returns.values, annual_cov.values, num_assets, ret_range,
    )

    # 6. Visualization
    ms_ret, ms_vol, _ = portfolio_performance(ws, annual_returns.values, annual_cov.values)
    mv_ret, mv_vol, _ = portfolio_performance(wv, annual_returns.values, annual_cov.values)

    plot_results(
        results, weights_record, TICKERS,
        ms_ret, ms_vol, mv_ret, mv_vol,
        ret_range, efficient_vols,
    )


if __name__ == "__main__":
    main()
