import argparse, os, json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def load_trades(path, pnl_col, date_col_guess=None):
    df = pd.read_csv(path)
    # Date column: prefer explicit, otherwise try common names
    date_cols = [date_col_guess] if date_col_guess else []
    date_cols += ["exit_date", "close_date", "open_date", "date"]
    date_col = next((c for c in date_cols if c in df.columns), None)
    if not date_col:
        raise SystemExit(f"Could not infer a date column in {path}. Have columns: {df.columns.tolist()}")
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col).reset_index(drop=True)
    if pnl_col not in df.columns:
        raise SystemExit(f"Missing PnL column '{pnl_col}' in {path}. Have: {df.columns.tolist()}")
    return df, date_col

def equity_from_trades(df, date_col, pnl_col):
    # Per-trade cumulative (simple and consistent for both runs)
    cum = df[pnl_col].cumsum()
    series = pd.Series(cum.values, index=df[date_col].dt.normalize())
    # Collapse multiple trades per day to last value
    series = series.groupby(series.index).last()
    return series

def compute_drawdown(equity):
    peak = equity.cummax()
    dd = equity - peak
    return dd.min()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True, help="Path to baseline trades.csv")
    ap.add_argument("--early", required=True, help="Path to early trades_early.csv")
    ap.add_argument("--outdir", required=True, help="Folder to write chart + metrics")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    base_df, base_date = load_trades(args.baseline, pnl_col="pnl", date_col_guess="close_date")
    early_df, early_date = load_trades(args.early, pnl_col="pnl_exit", date_col_guess="exit_date")

    base_eq = equity_from_trades(base_df, base_date, "pnl")
    early_eq = equity_from_trades(early_df, early_date, "pnl_exit")

    # Align on a common date index
    idx = sorted(set(base_eq.index) | set(early_eq.index))
    base_eq = base_eq.reindex(idx).ffill().fillna(0.0)
    early_eq = early_eq.reindex(idx).ffill().fillna(0.0)

    # Metrics
    base_stats = {
        "trades": int(len(base_df)),
        "total_pnl": float(base_df["pnl"].sum()),
        "avg_pnl": float(base_df["pnl"].mean()),
        "win_rate": float((base_df["pnl"] > 0).mean()*100),
        "max_drawdown": float(compute_drawdown(base_eq)),
    }
    early_stats = {
        "trades": int(len(early_df)),
        "total_pnl": float(early_df["pnl_exit"].sum()),
        "avg_pnl": float(early_df["pnl_exit"].mean()),
        "win_rate": float((early_df["pnl_exit"] > 0).mean()*100),
        "max_drawdown": float(compute_drawdown(early_eq)),
    }
    comp = {
        "baseline": base_stats,
        "early_exit": early_stats,
        "delta": {
            "total_pnl": float(early_stats["total_pnl"] - base_stats["total_pnl"]),
            "win_rate": float(early_stats["win_rate"] - base_stats["win_rate"]),
            "max_drawdown": float(early_stats["max_drawdown"] - base_stats["max_drawdown"]),
        }
    }
    with open(os.path.join(args.outdir, "equity_compare_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(comp, f, indent=2)

    # Plot
    plt.figure(figsize=(11,6))
    plt.plot(idx, base_eq.values, label="Baseline (expiry)", linewidth=2)
    plt.plot(idx, early_eq.values, label="Early Exit (M2M)", linewidth=2)
    plt.title("Equity Curve: Baseline vs Early Exit")
    plt.xlabel("Date")
    plt.ylabel("Cumulative P&L ($)")
    plt.grid(True)
    plt.legend()
    out_png = os.path.join(args.outdir, "equity_compare.png")
    plt.tight_layout()
    plt.savefig(out_png, dpi=130)
    print(f"Saved: {out_png}")
    print(f"Saved metrics: {os.path.join(args.outdir, 'equity_compare_metrics.json')}")

if __name__ == "__main__":
    main()
