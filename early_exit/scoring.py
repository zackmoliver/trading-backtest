from __future__ import annotations
import pandas as pd
import numpy as np

def clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))

def momentum_subscore(prices: pd.DataFrame) -> float:
    close = prices["close"].astype(float)
    r1m = close.pct_change(21).iloc[-1]
    r3m = close.pct_change(63).iloc[-1]
    r6m = close.pct_change(126).iloc[-1]
    def squash(r): return 1.0 / (1.0 + np.exp(-8 * r))
    vals = [squash(x) for x in [r1m, r3m, r6m] if pd.notna(x)]
    return float(np.mean(vals)) if vals else 0.5

def trend_subscore(prices: pd.DataFrame) -> float:
    close = prices["close"].astype(float)
    ma20 = close.rolling(20).mean().iloc[-1]
    ma50 = close.rolling(50).mean().iloc[-1]
    ma200 = close.rolling(min(200,len(close))).mean().iloc[-1]
    score = 0.0
    score += 0.4 if close.iloc[-1] > ma20 else 0.0
    score += 0.3 if close.iloc[-1] > ma50 else 0.0
    score += 0.3 if close.iloc[-1] > ma200 else 0.0
    return clamp01(score)

def earnings_subscore(days_to_earnings: int | None) -> float:
    if days_to_earnings is None: return 0.5
    if days_to_earnings < 3: return 0.2
    if days_to_earnings < 7: return 0.35
    if days_to_earnings < 14: return 0.5
    if days_to_earnings < 30: return 0.65
    return 0.75

def options_iv_subscore(iv_rank: float) -> float:
    return float(max(0.0, min(1.0, iv_rank)))

def sentiment_subscore(_: str | None = None) -> float:
    return 0.5

def sector_subscore(_: str | None = None) -> float:
    return 0.5

def composite_score(weights: dict, **subs) -> float:
    total = 0.0
    denom = 0.0
    for k, v in subs.items():
        w = float(weights.get(k, 0.0))
        total += w * float(v)
        denom += w
    return float(total / denom) if denom > 0 else 0.0
