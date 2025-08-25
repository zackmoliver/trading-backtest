# backtest/autotrader_ai/build_dataset.py
import argparse
import os
from pathlib import Path

import pandas as pd

# ---- SIMPLE, BULLETPROOF IMPORT FOR LOCAL FEATURES ----
HERE = os.path.dirname(__file__)
FEATURES_DIR = os.path.join(HERE, "features")
if FEATURES_DIR not in os.sys.path:
    os.sys.path.append(FEATURES_DIR)

from ta_features import bundle_indicators  # noqa: E402


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bars', required=True)
    ap.add_argument('--trades', required=True)
    ap.add_argument('--scores', required=True)
    ap.add_argument('--out', required=True)
    return ap.parse_args()


def enrich_bars_with_indicators(bars: pd.DataFrame) -> pd.DataFrame:
    out = []
    for sym, g in bars.groupby("symbol"):
        g = g.sort_values("date").reset_index(drop=True)
        feats = bundle_indicators(g[["open", "high", "low", "close"]].copy())
        g = pd.concat([g, feats], axis=1)
        out.append(g)
    return pd.concat(out, axis=0).reset_index(drop=True)


def main():
    a = parse()

    # Load inputs
    bars = pd.read_csv(a.bars, parse_dates=['date'])
    trades = pd.read_csv(a.trades, parse_dates=['open_date', 'close_date'])
    scores = pd.read_csv(a.scores, parse_dates=['date'])

    # Ensure OHLC columns exist (close is required)
    for col in ("open", "high", "low", "close"):
        if col not in bars.columns:
            if col == "close":
                raise ValueError("bars CSV must include a 'close' column")
            bars[col] = bars.get("close", 0.0)

    # TA features on bars
    bars = enrich_bars_with_indicators(bars)

    # Join scores to trades at (symbol, open_date == date)
    s = scores.rename(columns={'date': 'open_date'})
    df = trades.merge(s, on=['symbol', 'open_date'], how='left')

    # Bring TA features by aligning trade open_date to bars.date per symbol
    bars_ren = bars.rename(columns={'date': 'open_date'})
    df = df.merge(
        bars_ren[
            [
                "symbol", "open_date",
                "ema20", "ema50", "ema200",
                "rsi14", "macd", "macd_sig", "macd_hist",
                "bb_width", "atr14", "fib_conf",
                "golden_cross", "higher_highs_5", "higher_lows_5", "body_ratio",
                "indicator_conf",
            ]
        ],
        on=['symbol', 'open_date'],
        how='left'
    )

    # Labels
    df['label_pnl'] = df['pnl'].fillna(0.0).astype(float)
    df['label_win'] = (df['label_pnl'] > 0).astype(int)

    # Time numeric for time-based split (pandas 2.x safe)
    df['open_date_norm'] = (df['open_date'].astype('int64') // 10**9)

    # Fill NaNs in numeric columns
    for c in df.columns:
        if df[c].dtype.kind in 'biufc':
            df[c] = df[c].fillna(0.0)

    Path(os.path.dirname(a.out)).mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print('Wrote', a.out, 'rows=', len(df))


if __name__ == '__main__':
    main()
