import os, pandas as pd

ROOT = os.path.dirname(__file__)
bars = os.path.join(ROOT, "..", "data", "bars_sample.csv")
trades = os.path.join(ROOT, "..", "runs", "24mo", "trades.csv")
scores = os.path.join(ROOT, "..", "runs", "24mo", "scorecards.csv")
dataset = os.path.join(ROOT, "data", "dataset.parquet")

def exists(p): return os.path.exists(p), p

print("Files:")
for pth in [bars, trades, scores, dataset]:
    e, p = exists(pth)
    print(f"  {p}: {'OK' if e else 'MISSING'}")

if os.path.exists(trades):
    df_t = pd.read_csv(trades)
    print("\ntrades.csv rows:", len(df_t))
    print(df_t.head(3).to_string(index=False))

if os.path.exists(scores):
    df_s = pd.read_csv(scores)
    print("\nscorecards.csv rows:", len(df_s))
    print(df_s.head(3).to_string(index=False))

if os.path.exists(bars):
    df_b = pd.read_csv(bars)
    print("\nbars_sample.csv rows:", len(df_b), "symbols:", df_b['symbol'].nunique())
    print(df_b.head(3).to_string(index=False))
