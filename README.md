# Portfolio Optimization — Modern Portfolio Theory (MPT)

A Python implementation of **Modern Portfolio Theory** that analyzes and optimizes a portfolio of technology stocks (**AAPL, GOOG, AMZN, NVDA**) using Monte Carlo simulation and mathematical optimization.

---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
- [Script Walkthrough](#script-walkthrough)
- [Output](#output)
- [Configuration](#configuration)
- [Prompts Used](#prompts-used)

---

## Overview

This project demonstrates a complete end-to-end workflow for portfolio optimization:

1. **Fetch** historical stock price data from Yahoo Finance
2. **Analyze** individual stock returns, volatility, and correlations
3. **Simulate** 50,000 random portfolios via Monte Carlo methods
4. **Optimize** mathematically for the best risk-adjusted portfolios
5. **Visualize** the efficient frontier and optimal weight allocations

---

## Project Structure

```
portfolio_optimization/
├── portfolio_optimization.py   # Main script — full MPT implementation
├── requirements.txt            # Python dependencies
├── efficient_frontier.png      # Generated chart (after running script)
└── README.md                   # This file
```

---

## Prerequisites

- **Python 3.10+**
- Internet connection (to fetch stock data from Yahoo Finance)

---

## Installation

```bash
# Clone or navigate to the project directory
cd portfolio_optimization

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

| Package        | Purpose                                      |
|----------------|----------------------------------------------|
| `yfinance`     | Download historical stock prices from Yahoo   |
| `numpy`        | Numerical computations & random sampling      |
| `pandas`       | Data manipulation & statistical analysis      |
| `scipy`        | Constrained portfolio optimization (SLSQP)    |
| `matplotlib`   | Plotting the efficient frontier & charts       |

---

## Usage

```bash
python portfolio_optimization.py
```

The script runs fully autonomously — no user input required. It will:

1. Download price data and print stock statistics to the console
2. Run 50,000 Monte Carlo portfolio simulations
3. Solve for the mathematically optimal portfolios
4. Display an interactive chart and save it to `efficient_frontier.png`

---

## Script Walkthrough

### `portfolio_optimization.py`

The script is organized into 8 clearly separated sections:

| # | Section | Function(s) | Description |
|---|---------|-------------|-------------|
| 1 | **Data Fetching** | `fetch_stock_data()` | Downloads adjusted-close prices for AAPL, GOOG, AMZN, NVDA from Yahoo Finance (Jan 2020 – today) using the `yfinance` library. |
| 2 | **Statistics** | `compute_statistics()` | Computes daily **log returns** (continuously compounded), annualized return and volatility per stock, and the full correlation matrix. |
| 3 | **Portfolio Performance** | `portfolio_performance()` | Given a weight vector, calculates the portfolio's annualized return, volatility, and **Sharpe ratio**. Used by both the simulator and the optimizer. |
| 4 | **Monte Carlo Simulation** | `simulate_portfolios()` | Generates **50,000 random weight allocations** (each summing to 1.0), evaluates each portfolio, and stores return / risk / Sharpe ratio results. |
| 5 | **Mathematical Optimization** | `optimize_portfolio()`, `neg_sharpe()`, `portfolio_volatility()` | Uses `scipy.optimize.minimize` with the **SLSQP** method to find: (a) the **Maximum Sharpe Ratio** portfolio (best risk-adjusted return), and (b) the **Minimum Volatility** portfolio (lowest risk). Both are subject to long-only constraints (weights ∈ [0, 1]) and full-investment constraint (weights sum to 1). |
| 6 | **Efficient Frontier** | `compute_efficient_frontier()` | For 100 target return levels between the min-volatility and max-Sharpe portfolios, solves for the minimum-volatility portfolio at each level — tracing the classic efficient frontier curve. |
| 7 | **Visualization** | `plot_results()` | Produces a two-panel figure: **(Left)** Scatter plot of all 50,000 simulated portfolios colored by Sharpe ratio, with the efficient frontier curve and optimal portfolios marked as stars. **(Right)** Grouped bar chart comparing the asset weights of the Max-Sharpe and Min-Volatility portfolios. |
| 8 | **Console Output** | `print_optimal()` | Pretty-prints each optimized portfolio's return, volatility, Sharpe ratio, and per-stock weight allocation with visual bar indicators. |

### Key Design Decisions

- **Log returns** — used instead of simple returns for better statistical properties (additivity over time, closer to normal distribution)
- **Risk-free rate = 5%** — reflects current Treasury yields; easily configurable
- **Long-only constraint** — no short selling allowed (weights between 0–100%)
- **Reproducibility** — `np.random.seed(42)` ensures identical Monte Carlo results across runs

---

## Output

### Console Output (sample)

```
📥  Fetching data for AAPL, GOOG, AMZN, NVDA  (2020-01-01 → 2026-02-25) …
    ✔ 1540 trading days retrieved.

════════════════════════════════════════════════════════════
  INDIVIDUAL STOCK STATISTICS (annualized)
════════════════════════════════════════════════════════════
      Ann. Return (%)  Ann. Volatility (%)
AAPL            25.43                29.87
GOOG            28.12                33.45
AMZN            18.76                35.21
NVDA            75.34                56.12

🎲  Simulating 50,000 random portfolios …
    ✔ Simulation complete.

════════════════════════════════════════════════════════════
  MAX SHARPE RATIO PORTFOLIO
════════════════════════════════════════════════════════════
  Expected Annual Return :    xx.xx %
  Annual Volatility      :    xx.xx %
  Sharpe Ratio           :    x.xxxx
```

### Generated Chart

After execution, `efficient_frontier.png` is saved with:

- **Left panel** — Efficient frontier scatter plot (50,000 portfolios colored by Sharpe ratio)
- **Right panel** — Bar chart comparing optimal portfolio weights

---

## Configuration

All tunable parameters are defined at the top of the script:

```python
TICKERS = ["AAPL", "GOOG", "AMZN", "NVDA"]   # stocks to analyze
START_DATE = "2020-01-01"                       # data start date
RISK_FREE_RATE = 0.05                           # annualized risk-free rate
NUM_PORTFOLIOS = 50_000                         # Monte Carlo simulations
TRADING_DAYS = 252                              # trading days per year
```

To customize: edit these values directly, then re-run the script.

---

## Prompts Used

The following prompts were used with **GitHub Copilot (Claude)** to generate this project:

### Prompt 1 — Script Generation

> *"You are a senior software developer, who want to write a python script to implement Modern Portfolio Theory (MPT) to analyze and optimize technology stocks - AAPL, GOOG, AMZN, and NVDA. Demonstrates a complete flow from fetching stock data to simulate thousands of random portfolios and optimizing the best one mathematically"*

This single prompt generated the complete `portfolio_optimization.py` script including:
- Yahoo Finance data fetching via `yfinance`
- Log return computation and annualized statistics
- 50,000-portfolio Monte Carlo simulation
- `scipy.optimize.minimize` (SLSQP) for Max Sharpe and Min Volatility portfolios
- Efficient frontier calculation
- Two-panel matplotlib visualization
- `requirements.txt` with all dependencies

### Prompt 2 — README Generation

> *"Create a readme file detailing generated python script and prompts used"*

This prompt generated the current `README.md` documenting the project structure, script walkthrough, configuration options, and the prompts used during development.

---

## License

This project is provided for educational and demonstration purposes.
