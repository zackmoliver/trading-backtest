import argparse, os
import pandas as pd
from pathlib import Path

try:
    from features.ta_features import bundle_indicators
except Exception:
    # Local import fallback
    from .features.ta_features import bundle_indicators  # type: ignore

def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bars', required=True)
    ap.add_argument('--trades', required=True)
    ap.add_argument('--scores', required=True)
    ap.add_argument('--out', required=True)
    return ap.parse_args()

def enrich_bars_with_indicators(bars: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for sym, g in bars.groupby("symbol"):
        g = g.sort_values("date").reset_index(drop=True)
        feats = bundle_indicators(g[["open","high","low","close"]].copy())
        g = pd.concat([g, feats], axis=1)
        parts.append(g)
    return pd.concat(parts, axis=0).reset_index(drop=True)

def main():
    a = parse()
    bars = pd.read_csv(a.bars, parse_dates=['date'])
    trades = pd.read_csv(a.trades, parse_dates=['open_date','close_date'])
    scores = pd.read_csv(a.scores, parse_dates=['date'])

    bars = enrich_bars_with_indicators(bars)

    s = scores.rename(columns={'date':'open_date'})
    df = trades.merge(s, on=['symbol','open_date'], how='left')

    b = bars.rename(columns={'date':'open_date'})
    keep = ["symbol","open_date","ema20","ema50","ema200","rsi14","macd","macd_sig","macd_hist",
            "bb_width","atr14","fib_conf","golden_cross","higher_highs_5","higher_lows_5","body_ratio","indicator_conf"]
    df = df.merge(b[keep], on=['symbol','open_date'], how='left')

    # Labels
    df['label_pnl'] = df['pnl'].fillna(0.0).astype(float)
    df['label_win'] = (df['label_pnl'] > 0).astype(int)

    # Numeric time
    df['open_date_norm'] = (df['open_date'].astype('int64') // 10**9)

    # Fill numeric NaNs
    for c in df.columns:
        if df[c].dtype.kind in 'biufc':
            df[c] = df[c].fillna(0.0)

    Path(os.path.dirname(a.out)).mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print('Wrote', a.out, 'rows=', len(df))

if __name__ == '__main__':
    main()
