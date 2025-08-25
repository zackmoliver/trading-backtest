import os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def equity_from_curves(df: pd.DataFrame):
    # sum normalized curves -> equity proxy
    eq = df.filter(like="curve").sum(axis=1).cumsum()
    return eq

def summarize_equity(equity: pd.Series):
    ret = equity.diff().fillna(0)
    total_return = (equity.iloc[-1] - equity.iloc[0])
    ann_vol = ret.std() * np.sqrt(252) if len(ret) > 1 else 0.0
    sharpe = (ret.mean() / ret.std()) * np.sqrt(252) if ret.std() > 0 else 0.0
    max_dd = (equity / equity.cummax() - 1.0).min()
    return {
        "final_equity": float(round(equity.iloc[-1],2)),
        "total_return": float(round(total_return,2)),
        "sharpe_like": float(round(sharpe,2)),
        "max_drawdown_pct": float(round(100*max_dd,2)),
    }

def main():
    curves = "reports/wf_v1/walkforward_curves.csv"
    out_img = "reports/wf_v1/equity_curve.png"
    out_json = "reports/wf_v1/diagnostics.json"

    if not os.path.exists(curves):
        print("[WARN] walkforward_curves.csv not found")
        return

    df = pd.read_csv(curves)
    equity = equity_from_curves(df)
    summary = summarize_equity(equity)

    # plot
    plt.figure(figsize=(10,6))
    plt.plot(equity, label="Equity (proxy)")
    plt.title("Walk-Forward Equity Curve (Proxy)")
    plt.xlabel("t")
    plt.ylabel("Equity (arb units)")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_img, dpi=120)

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Wrote:", out_img, "and", out_json)

if __name__ == "__main__":
    main()
