import numpy as np
import pandas as pd

def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

def rsi(series: pd.Series, length=14):
    delta = series.diff()
    up = np.where(delta > 0, delta, 0.0)
    down = np.where(delta < 0, -delta, 0.0)
    roll_up = pd.Series(up).rolling(length).mean()
    roll_down = pd.Series(down).rolling(length).mean()
    rs = roll_up / (roll_down + 1e-9)
    return 100 - (100 / (1 + rs))

def macd(series: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = ema(series, fast)
    ema_slow = ema(series, slow)
    macd_line = ema_fast - ema_slow
    macd_sig = macd_line.ewm(span=signal, adjust=False).mean()
    macd_hist = macd_line - macd_sig
    return macd_line, macd_sig, macd_hist

def atr(high: pd.Series, low: pd.Series, close: pd.Series, length=14):
    prev_close = close.shift(1)
    tr = pd.concat([high-low, (high-prev_close).abs(), (low-prev_close).abs()], axis=1).max(axis=1)
    return tr.rolling(length).mean()

def bb_width(series: pd.Series, length=20, mult=2.0):
    ma = series.rolling(length).mean()
    sd = series.rolling(length).std()
    upper = ma + mult*sd
    lower = ma - mult*sd
    return (upper - lower) / (ma + 1e-9)

def fib_confluence(close: pd.Series, lookback=60):
    # crude: measure proximity to common fib retracement levels relative to rolling max/min
    roll_max = close.rolling(lookback).max()
    roll_min = close.rolling(lookback).min()
    rng = (roll_max - roll_min).replace(0, np.nan)
    pos = (close - roll_min) / (rng + 1e-9)
    levels = np.array([0.236, 0.382, 0.5, 0.618, 0.786])
    # distance to nearest level (smaller -> stronger confluence). invert to score
    dist = np.min(np.abs(pos.values.reshape(-1,1) - levels.reshape(1,-1)), axis=1)
    score = 1.0 - pd.Series(dist, index=close.index).clip(0,1)
    return score

def simple_candles(df_ohlc: pd.DataFrame):
    body = (df_ohlc['close'] - df_ohlc['open']).abs()
    rng = (df_ohlc['high'] - df_ohlc['low']).replace(0, np.nan)
    body_ratio = (body / (rng + 1e-9)).fillna(0.0)
    higher_highs_5 = (df_ohlc['high'] > df_ohlc['high'].shift(1)).rolling(5).mean()
    higher_lows_5  = (df_ohlc['low']  > df_ohlc['low'].shift(1)).rolling(5).mean()
    return body_ratio, higher_highs_5, higher_lows_5

def bundle_indicators(ohlc: pd.DataFrame) -> pd.DataFrame:
    o = ohlc['open'].astype(float)
    h = ohlc['high'].astype(float)
    l = ohlc['low'].astype(float)
    c = ohlc['close'].astype(float)

    out = pd.DataFrame(index=ohlc.index)
    out['ema20'] = ema(c, 20)
    out['ema50'] = ema(c, 50)
    out['ema200'] = ema(c, 200)
    out['rsi14'] = rsi(c, 14)
    out['macd'], out['macd_sig'], out['macd_hist'] = macd(c)
    out['atr14'] = atr(h, l, c, 14)
    out['bb_width'] = bb_width(c, 20, 2.0)
    out['fib_conf'] = fib_confluence(c, 60)

    # simple pattern flags
    out['golden_cross'] = ((out['ema50'] > out['ema200']).astype(float))
    body_ratio, hh5, hl5 = simple_candles(pd.DataFrame({'open':o,'high':h,'low':l,'close':c}))
    out['body_ratio'] = body_ratio
    out['higher_highs_5'] = hh5
    out['higher_lows_5']  = hl5

    # aggregate confidence (scaled)
    num = ['rsi14','macd','macd_sig','macd_hist','bb_width','atr14','fib_conf','body_ratio','higher_highs_5','higher_lows_5']
    out['indicator_conf'] = out[num].apply(lambda row: pd.Series(row).rank(pct=True).mean(), axis=1)
    return out.fillna(0.0)
