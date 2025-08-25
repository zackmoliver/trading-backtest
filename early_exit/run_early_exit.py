from __future__ import annotations
import argparse, os, json
import pandas as pd
import numpy as np
from tqdm import tqdm
from data_providers import make_provider
from early_exit import simulate_with_early_exit
from dateutil.relativedelta import relativedelta

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-runs", required=True, help="Path to baseline runs folder (contains trades.csv and scorecards.csv)")
    ap.add_argument("--config", required=True, help="Config with early_exit settings")
    ap.add_argument("--outdir", required=True, help="Output folder to write early-exit trades and comparison metrics")
    ap.add_argument("--start", required=False, help="Optional start date to fetch price coverage")
    ap.add_argument("--end", required=False, help="Optional end date to fetch price coverage")
    return ap.parse_args()

def load_yaml(path: str):
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def main():
    args = parse_args()
    cfg = load_yaml(args.config)
    data_cfg = cfg.get("data", {})
    provider = make_provider(data_cfg.get("provider"), data_cfg.get("cache_dir", ".cache"))

    base_trades_path = os.path.join(args.baseline_runs, "trades.csv")
    if not os.path.exists(base_trades_path):
        raise SystemExit(f"Missing baseline trades file: {base_trades_path}")
    trades = pd.read_csv(base_trades_path)
    trades["open_date"] = pd.to_datetime(trades["open_date"]).dt.strftime("%Y-%m-%d")
    trades["close_date"] = pd.to_datetime(trades["close_date"]).dt.strftime("%Y-%m-%d")

    # Preload price series for all symbols across the needed window
    start = args.start or min(trades["open_date"])
    end = args.end or max(trades["close_date"])
    syms = sorted(trades["symbol"].unique().tolist())
    prices_map = {}
    for sym in tqdm(syms, desc="Loading price data"):
        prices = provider.get_prices(sym, start, end, cache_dir=data_cfg.get("cache_dir",".cache"))
        prices_map[sym] = prices

    early_df = simulate_with_early_exit(trades, prices_map, cfg)

    os.makedirs(args.outdir, exist_ok=True)
    early_df.to_csv(os.path.join(args.outdir, "trades_early.csv"), index=False)

    # Basic comparison metrics
    baseline_total = trades["pnl"].sum()
    early_total = early_df["pnl_exit"].sum()
    baseline_win = (trades["pnl"] > 0).mean()
    early_win = (early_df["pnl_exit"] > 0).mean()

    metrics = {
        "baseline": {"total_pnl": float(baseline_total), "win_rate": float(baseline_win)},
        "early_exit": {"total_pnl": float(early_total), "win_rate": float(early_win)},
        "delta_pnl": float(early_total - baseline_total),
        "delta_win_rate": float(early_win - baseline_win)
    }
    with open(os.path.join(args.outdir, "compare_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
