# Autotrader AI – Plug‑and‑Play Bundle (Verified)

This bundle is designed to drop into:
`C:\Users\zackm\trading-backtest\backtest\autotrader_ai\`

## What’s inside

- `build_dataset.py` — merge trades + scorecards + OHLC bars, add TA bundle (EMA, RSI, MACD, ATR, BB width), Fibonacci confluence, simple candlestick features; writes `data\dataset.parquet`.
- `train_meta.py` — trains RF or LightGBM (`--model auto` selects based on data size). Optional Optuna HPO via `--optuna-trials N`. Saves `models\autotrader_v1\policy.pkl` with fitted objects and feature columns.
- `inference/policy_infer.py` — loads `policy.pkl` and returns a strategy suggestion with params (credit vs debit, DTE, width) from model scores.
- `diagnostics/failure_analysis.py` — reads `reports\wf_v1\walkforward_curves.csv` and flags stretches with large drawdowns; emits `diagnostics.json` and `equity_curve.png` if possible.
- `diagnostics/plot_curves.py` — quick plot helper for the walk-forward curves.
- `scripts/train_ai.bat` — one‑tap: creates/activates venv (if needed), installs deps, builds dataset, trains, evaluates, runs diagnostics.
- `scripts/self_check.py` — **smoke test**: verifies paths, imports, and does a synthetic single-row inference.

## Expected inputs

- `..\runs\6mo_ai\trades.csv`
- `..\runs\6mo_ai\scorecards.csv`
- `..\data\bars_sample.csv`

> Change those in `scripts/train_ai.bat` if your folders differ.

## Quick start

1. Open Developer Command Prompt for VS 2022.
2. `cd /d C:\Users\zackm\trading-backtest\backtest\autotrader_ai`
3. Run: `scripts\train_ai.bat`

After it finishes, check:
- `models\autotrader_v1\policy.pkl`
- `reports\wf_v1\walkforward_curves.csv`
- `reports\wf_v1\equity_curve.png`
- `reports\wf_v1\diagnostics.json`

If anything fails, run the smoke test:
`python scripts\self_check.py`
