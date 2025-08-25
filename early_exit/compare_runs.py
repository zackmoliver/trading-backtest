from __future__ import annotations
import argparse, json, os
import pandas as pd
import numpy as np

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True, help="baseline trades.csv file")
    ap.add_argument("--early", required=True, help="early trades_early.csv file")
    ap.add_argument("--outdir", required=True, help="where to write comparison report CSVs")
    return ap.parse_args()

def agg(df, pnl_col: str):
    return {
        "trades": len(df),
        "win_rate": float((df[pnl_col] > 0).mean() * 100),
        "total_pnl": float(df[pnl_col].sum()),
        "avg_pnl": float(df[pnl_col].mean()),
        "max_profit": float(df[pnl_col].max()),
        "max_loss": float(df[pnl_col].min()),
    }

def main():
    args = parse_args()
    base = pd.read_csv(args.baseline)
    early = pd.read_csv(args.early)

    os.makedirs(args.outdir, exist_ok=True)

    # Overall
    overall = {
        "baseline": agg(base, "pnl"),
        "early_exit": agg(early, "pnl_exit"),
    }
    with open(os.path.join(args.outdir, "overall.json"), "w", encoding="utf-8") as f:
        json.dump(overall, f, indent=2)

    # Strategy-level
    base_strat = base.groupby("strategy")["pnl"].agg(["count","mean","sum"]).reset_index()
    early_strat = early.groupby("strategy")["pnl_exit"].agg(["count","mean","sum"]).reset_index()
    base_strat.to_csv(os.path.join(args.outdir, "baseline_by_strategy.csv"), index=False)
    early_strat.to_csv(os.path.join(args.outdir, "early_by_strategy.csv"), index=False)

    # Symbol-level
    base_sym = base.groupby("symbol")["pnl"].agg(["count","mean","sum"]).reset_index()
    early_sym = early.groupby("symbol")["pnl_exit"].agg(["count","mean","sum"]).reset_index()
    base_sym.to_csv(os.path.join(args.outdir, "baseline_by_symbol.csv"), index=False)
    early_sym.to_csv(os.path.join(args.outdir, "early_by_symbol.csv"), index=False)

    print("Wrote comparison artifacts to", args.outdir)

if __name__ == "__main__":
    main()
