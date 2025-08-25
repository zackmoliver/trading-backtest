import numpy as np
import pandas as pd

def ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()

def rsi(close: pd.Series, length: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0.0).rolling(length).mean()
    down = (-d.clip(upper=0.0)).rolling(length).mean()
    rs = up / down.replace(0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

def macd(close: pd.Series, fast=12, slow=26, signal=9):
    f = ema(close, fast); s = ema(close, slow)
    line = f - s; sig = ema(line, signal); hist = line - sig
    return line, sig, hist

def bollinger(close: pd.Series, n=20, k=2.0):
    m = close.rolling(n).mean()
    sd = close.rolling(n).std(ddof=0)
    upper = m + k*sd; lower = m - k*sd
    width = (upper - lower) / m.replace(0, np.nan)
    return m, upper, lower, width

def atr(high: pd.Series, low: pd.Series, close: pd.Series, n=14):
    pc = close.shift(1)
    tr = pd.concat([(high-low), (high-pc).abs(), (low-pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()

def fib_confluence(close: pd.Series, lookback: int = 120) -> pd.Series:
    if len(close) < lookback:
        return pd.Series(0.0, index=close.index)
    hi = close.rolling(lookback).max()
    lo = close.rolling(lookback).min()
    rng = (hi - lo).replace(0, np.nan)
    levels = [0.236, 0.382, 0.5, 0.618, 0.786]
    pos = (close - lo) / rng
    dists = pd.concat([(pos - l).abs() for l in levels], axis=1).min(axis=1)
    return (1.0 - dists.clip(0, 1.0)).fillna(0.0)

def pattern_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    c, h, l = df["close"], df["high"], df["low"]
    o = df["open"] if "open" in df.columns else c
    ema20, ema50 = ema(c, 20), ema(c, 50)
    out["golden_cross"] = (ema20 > ema50).astype(int)
    out["higher_highs_5"] = (h.diff() > 0).rolling(5).sum().fillna(0)
    out["higher_lows_5"]  = (l.diff() > 0).rolling(5).sum().fillna(0)
    body = (c - o).abs(); rng = (h - l).replace(0, np.nan)
    out["body_ratio"] = (body / rng).fillna(0.0)
    return out.fillna(0.0)

def bundle_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    c,h,l = df["close"], df["high"], df["low"]
    out["ema20"], out["ema50"], out["ema200"] = ema(c,20), ema(c,50), ema(c,200)
    out["rsi14"] = rsi(c,14)
    macd_line, sig, hist = macd(c)
    out["macd"], out["macd_sig"], out["macd_hist"] = macd_line, sig, hist
    _, _, _, width = bollinger(c,20,2.0)
    out["bb_width"] = width.fillna(0.0)
    out["atr14"] = atr(h,l,c,14).fillna(0.0)
    out["fib_conf"] = fib_confluence(c,120)
    out = out.join(pattern_features(df))

    bullish = 0
    bullish += (out["ema20"] > out["ema50"]).astype(int)
    bullish += (out["rsi14"].between(45,70)).astype(int)
    bullish += (out["macd_hist"] > 0).astype(int)
    bullish += (out["bb_width"] > out["bb_width"].rolling(50).median()).astype(int)
    out["indicator_conf"] = (bullish / 4.0).clip(0,1.0)
    return out.fillna(0.0)
