from __future__ import annotations
import pandas as pd
import numpy as np
from pricing import bs_call_put

def realized_vol_annual(close_series: pd.Series, lookback: int = 20) -> float:
    ret = np.log(close_series.astype(float)).diff()
    rv = ret.rolling(lookback).std().iloc[-1]
    if pd.isna(rv):
        return 0.3
    return float(rv * np.sqrt(252))

def mark_to_market(row, S: float, T_years: float, r: float, sigma: float) -> float:
    typ = row["strategy"]
    if typ == "bull_put_credit_spread":
        # value of short put - long put
        c_short, p_short = bs_call_put(S, row["k_short"], T_years, r, sigma)
        c_long, p_long = bs_call_put(S, row["k_long"], T_years, r, sigma)
        value = (p_short - p_long) * 100.0  # spread price in dollars
        pnl = row["credit"] * 100.0 - value  # credit received minus current value to buy back
        return pnl
    elif typ == "bull_call_debit_spread":
        c_long, p_long = bs_call_put(S, row["k_long"], T_years, r, sigma)
        c_short, p_short = bs_call_put(S, row["k_short"], T_years, r, sigma)
        value = (c_long - c_short) * 100.0
        pnl = value - row["debit"] * 100.0
        return pnl
    return 0.0

def simulate_with_early_exit(trades_df: pd.DataFrame, prices_map: dict[str, pd.DataFrame], config: dict):
    ee = config.get("early_exit", {})
    tgt_credit = float(ee.get("credit_spread_profit_target", 0.6))
    stop_mult = float(ee.get("credit_spread_stop_mult", 2.0))
    tgt_debit = float(ee.get("debit_spread_profit_target", 0.4))
    stop_debit = float(ee.get("debit_spread_stop", 0.5))
    exit_at_dte = int(ee.get("exit_at_dte", 21))
    r = 0.02  # risk-free proxy

    rows = []
    for idx, row in trades_df.iterrows():
        sym = row["symbol"]
        px = prices_map[sym]
        # Slice dates from open to close
        open_dt = pd.to_datetime(row["open_date"]).normalize()
        close_dt = pd.to_datetime(row["close_date"]).normalize()
        path = px[(px["date"] >= open_dt) & (px["date"] <= close_dt)].copy()
        if path.empty:
            # fallback to expiry payoff already in original PnL
            out = dict(row)
            out.update({"exit_date": row["close_date"], "exit_reason": "no_data", "pnl_exit": row.get("pnl", 0.0)})
            rows.append(out); continue

        # Set targets
        if row["strategy"] == "bull_put_credit_spread":
            max_profit = row["width"] * 100.0
            profit_target = tgt_credit * max_profit
            stop_loss = - stop_mult * row["credit"] * 100.0
        else:  # debit spread
            profit_target = tgt_debit * row["debit"] * 100.0
            stop_loss = - stop_debit * row["debit"] * 100.0

        exit_reason = "hold_to_expiry"
        pnl_exit = row.get("pnl", 0.0)
        exit_date = row["close_date"]

        # simulate day by day
        total_days = max(1, (close_dt - open_dt).days)
        for i, (_dt, s_close) in enumerate(zip(path["date"], path["close"])):
            days_left = max(0, (close_dt - _dt).days)
            T_years = max(0.0, days_left / 365.0)
            vol_ann = realized_vol_annual(path.loc[:path.index[i], "close"]) if i>0 else realized_vol_annual(path["close"])
            # Mark to market
            pnl_now = mark_to_market(row, float(s_close), T_years, r, vol_ann)

            # Check exits
            if row["strategy"] == "bull_put_credit_spread" and days_left <= exit_at_dte and pnl_now > 0:
                exit_reason = "time_exit"; pnl_exit = pnl_now; exit_date = _dt.strftime("%Y-%m-%d"); break
            if pnl_now >= profit_target:
                exit_reason = "profit_target"; pnl_exit = pnl_now; exit_date = _dt.strftime("%Y-%m-%d"); break
            if pnl_now <= stop_loss:
                exit_reason = "stop_loss"; pnl_exit = pnl_now; exit_date = _dt.strftime("%Y-%m-%d"); break

            # last day sets final pnl
            if i == len(path)-1:
                exit_reason = "expiry"; pnl_exit = pnl_now; exit_date = _dt.strftime("%Y-%m-%d")

        out = dict(row)
        out.update({"exit_date": exit_date, "exit_reason": exit_reason, "pnl_exit": float(pnl_exit)})
        rows.append(out)

    return pd.DataFrame(rows)
