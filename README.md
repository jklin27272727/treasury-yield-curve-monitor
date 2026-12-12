# Treasury Yield Curve Monitor

A live, self-updating site that reads the US Treasury curve the way a rates desk would: what it is pricing for the Fed, what it implies about recession risk, and how much risk a bond position carries.

**Live site:** https://jklin27272727.github.io/treasury-yield-curve-monitor/

## What it does

| Section | Method |
|---|---|
| Curve today vs. 1w / 1m / 1y / 2y ago | FRED H.15 constant-maturity yields, 1M–30Y |
| Nelson–Siegel fit | Grid search over λ, OLS for β (level / slope / curvature) |
| Zero & forward curves | Bootstrap semiannual discount factors from the fitted par curve; 1y1y, 5y5y, 10y10y forwards |
| Factor history | Weekly NS factors since 1981 with fixed Diebold–Li λ |
| Spreads & inversions | 2s10s, 3m10y, 5s30s with NBER recession shading, percentiles, z-scores |
| Recession model | Probit of NBER recession 12 months ahead on the 3m10y spread (Estrella–Mishkin / NY Fed), MLE by Newton–Raphson, refit every build |
| PCA | Eigen-decomposition of daily yield-change covariance, 5-year window |
| Risk | Modified duration, convexity, DV01, PCA-factor scenario P&L, ±100 bp shocks |
| Trade check | DV01-neutral 2s10s steepener sizing and trailing 1-year P&L |
| Regime | Bull/bear steepener/flattener/twist classification; 10Y realized bp vol |
| Commentary | Plain-English takeaways generated from the numbers on every build |

## How it stays live

`.github/workflows/update.yml` runs `build.py` every weekday after FRED posts new yields, commits the refreshed `site/data.json`, and redeploys GitHub Pages. No API keys required.

## Run locally

```bash
pip install -r requirements.txt
python build.py
python -m http.server -d site 8000
```

## Stack

Python (numpy, pandas) for data and analytics; static HTML + Plotly for the front end; GitHub Actions + Pages for scheduling and hosting.

*Not investment advice.*
