# backtest/autotrader_ai/features/ta_features.py
import numpy as np
import pandas as pd

def ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()

def rsi(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0).rolling(length).mean()
    down = (-delta.clip(upper=0.0)).rolling(length).mean()
    rs = up / (down.replace(0, np.nan))
    out = 100.0 - (100.0 / (1.0 + rs))
    return out.fillna(50.0)

def macd(close: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def bollinger(close: pd.Series, n=20, k=2.0):
    m = close.rolling(n).mean()
    sd = close.rolling(n).std(ddof=0)
    upper = m + k * sd
    lower = m - k * sd
    width = (upper - lower) / m.replace(0, np.nan)
    return m, upper, lower, width

def atr(high: pd.Series, low: pd.Series, close: pd.Series, n=14):
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(n).mean()

def fib_confluence(close: pd.Series, lookback: int = 120) -> pd.Series:
    """Simple swing-high/low over `lookback`, measure price’s distance to classic fib levels."""
    if len(close) < lookback:
        return pd.Series(0.0, index=close.index)
    sw = close.rolling(lookback)
    hi = sw.max()
    lo = sw.min()
    rng = (hi - lo).replace(0, np.nan)
    # classic retracement levels relative distance
    levels = [0.236, 0.382, 0.5, 0.618, 0.786]
    # normalized distance to the nearest level (smaller is more “confluent”)
    pos = (close - lo) / rng
    dists = pd.concat([(pos - l).abs() for l in levels], axis=1).min(axis=1)
    # invert to get “confidence” where higher = more confluence
    conf = (1.0 - dists.clip(0, 1.0)).fillna(0.0)
    return conf

def pattern_features(df_sym: pd.DataFrame) -> pd.DataFrame:
    """Tiny pattern proxies (no expensive ML): golden cross, higher-highs, engulfing-like body."""
    out = pd.DataFrame(index=df_sym.index)
    c = df_sym["close"]
    h = df_sym["high"]
    l = df_sym["low"]
    o = df_sym["open"] if "open" in df_sym.columns else c
    ema20 = ema(c, 20)
    ema50 = ema(c, 50)
    out["golden_cross"] = (ema20 > ema50).astype(int)

    # higher-high / higher-low streaks (last 5 bars)
    out["higher_highs_5"] = (h.diff() > 0).rolling(5).sum().fillna(0)
    out["higher_lows_5"]  = (l.diff() > 0).rolling(5).sum().fillna(0)

    # simple body dominance (engulfing-like)
    body = (c - o).abs()
    rng = (h - l).replace(0, np.nan)
    out["body_ratio"] = (body / rng).fillna(0.0)
    return out.fillna(0.0)

def bundle_indicators(df_sym: pd.DataFrame) -> pd.DataFrame:
    """Return a merged indicator frame aligned to df_sym.index."""
    out = pd.DataFrame(index=df_sym.index)
    c, h, l = df_sym["close"], df_sym["high"], df_sym["low"]
    out["ema20"] = ema(c, 20)
    out["ema50"] = ema(c, 50)
    out["ema200"] = ema(c, 200)
    out["rsi14"] = rsi(c, 14)
    macd_line, sig, hist = macd(c)
    out["macd"] = macd_line
    out["macd_sig"] = sig
    out["macd_hist"] = hist
    m, upper, lower, width = bollinger(c, 20, 2.0)
    out["bb_width"] = width.fillna(0.0)
    out["atr14"] = atr(h, l, c, 14).fillna(0.0)
    out["fib_conf"] = fib_confluence(c, 120)
    out = out.join(pattern_features(df_sym))
    # simple “indicator_confidence”: fraction of bullish conditions
    bullish = 0
    bullish += (out["ema20"] > out["ema50"]).astype(int)
    bullish += (out["rsi14"].between(45, 70)).astype(int)
    bullish += (out["macd_hist"] > 0).astype(int)
    bullish += (out["bb_width"] > out["bb_width"].rolling(50).median()).astype(int)
    out["indicator_conf"] = (bullish / 4.0).clip(0, 1.0)
    return out.fillna(0.0)
