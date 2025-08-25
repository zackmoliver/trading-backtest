import os
import pandas as pd
import numpy as np
import requests
import yfinance as yf
from utils import load_cached_prices, save_cached_prices

DATE_FMT = "%Y-%m-%d"

class DataProvider:
    def get_prices(self, symbol: str, start: str, end: str, cache_dir: str = ".cache") -> pd.DataFrame:
        raise NotImplementedError
    def get_next_earnings_days(self, symbol: str, ref_date: str):
        raise NotImplementedError
    def get_iv_rank_proxy(self, symbol: str, start: str, end: str, lookback_days: int = 252) -> float:
        raise NotImplementedError

class YahooProvider(DataProvider):
    def get_prices(self, symbol: str, start: str, end: str, cache_dir: str = ".cache") -> pd.DataFrame:
        cached = load_cached_prices(cache_dir, symbol)
        start_dt = pd.to_datetime(start)
        end_dt = pd.to_datetime(end)
        if cached is not None:
            if cached["date"].min() <= start_dt and cached["date"].max() >= end_dt:
                return cached[(cached["date"] >= start_dt) & (cached["date"] <= end_dt)].reset_index(drop=True)
        ticker = yf.Ticker(symbol)
        hist = ticker.history(start=start, end=(pd.to_datetime(end) + pd.Timedelta(days=1)).strftime(DATE_FMT))
        if hist.empty:
            raise RuntimeError(f"Yahoo returned no price data for {symbol}")
        df = hist.reset_index()
        if "Date" in df.columns:
            df = df.rename(columns={"Date": "date"})
        else:
            df = df.rename(columns={"index": "date"})
        df.columns = [c.lower() for c in df.columns]
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        df = df[["date", "open", "high", "low", "close", "volume"]].sort_values("date").reset_index(drop=True)
        save_cached_prices(cache_dir, symbol, df)
        return df[(df["date"] >= start_dt) & (df["date"] <= end_dt)].reset_index(drop=True)

    def get_next_earnings_days(self, symbol: str, ref_date: str):
        try:
            t = yf.Ticker(symbol)
            edf = t.get_earnings_dates(limit=12)
            if edf is None or edf.empty:
                return None
            ref = pd.to_datetime(ref_date)
            future = edf.index[edf.index >= ref].sort_values()
            if len(future) == 0:
                return None
            nxt = pd.to_datetime(future[0])
            return int((nxt - ref).days)
        except Exception:
            return None

    def get_iv_rank_proxy(self, symbol: str, start: str, end: str, lookback_days: int = 252) -> float:
        start_dt = (pd.to_datetime(start) - pd.Timedelta(days=lookback_days*2)).strftime(DATE_FMT)
        prices = self.get_prices(symbol, start_dt, end)
        if len(prices) < 60:
            return 0.5
        ret = np.log(prices["close"]).diff()
        rv20 = ret.rolling(20).std() * np.sqrt(252)
        cur = rv20.iloc[-1]
        hist = rv20.dropna()
        if len(hist) < 20:
            return 0.5
        rank = (hist < cur).mean()
        return float(max(0.0, min(1.0, rank)))

class PolygonProvider(YahooProvider):
    def __init__(self, api_key: str):
        self.api_key = api_key
    def get_prices(self, symbol: str, start: str, end: str, cache_dir: str = ".cache") -> pd.DataFrame:
        cached = load_cached_prices(cache_dir, symbol)
        start_dt = pd.to_datetime(start)
        end_dt = pd.to_datetime(end)
        if cached is not None and cached["date"].min() <= start_dt and cached["date"].max() >= end_dt:
            return cached[(cached["date"] >= start_dt) & (cached["date"] <= end_dt)].reset_index(drop=True)
        url = f"https://api.polygon.io/v2/aggs/ticker/{symbol}/range/1/day/{start}/{end}?adjusted=true&sort=asc&apiKey={self.api_key}"
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 200:
                data = r.json()
                results = data.get("results", [])
                if results:
                    import pandas as pd
                    df = pd.DataFrame(results)
                    df["date"] = pd.to_datetime(df["t"], unit="ms")
                    df = df.rename(columns={"o":"open","h":"high","l":"low","c":"close","v":"volume"})
                    df = df[["date","open","high","low","close","volume"]].sort_values("date").reset_index(drop=True)
                    save_cached_prices(cache_dir, symbol, df)
                    return df[(df["date"] >= start_dt) & (df["date"] <= end_dt)].reset_index(drop=True)
        except Exception:
            pass
        return super().get_prices(symbol, start, end, cache_dir)

def make_provider(preference: str | None, cache_dir: str = ".cache"):
    preference = (preference or "auto").lower()
    api_key = os.environ.get("POLYGON_API_KEY")
    if preference == "polygon" or (preference == "auto" and api_key):
        return PolygonProvider(api_key) if api_key else YahooProvider()
    return YahooProvider()
