from __future__ import annotations
from dataclasses import dataclass

@dataclass
class MarketContext:
    price: float
    iv_rank: float
    earnings_in_days: int | None
    liquidity_score: float

def suggest_strategy(score: float, ctx: MarketContext, rules: dict[str, float], risk_level: str = "moderate"):
    if score < 0.55:
        return {"type": "no-trade"}
    ivh = float(rules.get("iv_rank_high", 0.6))
    ivl = float(rules.get("iv_rank_low", 0.3))
    if ctx.iv_rank >= ivh and (ctx.earnings_in_days is None or ctx.earnings_in_days >= 7):
        return {"type": "bull_put_credit_spread", "width": max(2.0, round(ctx.price * 0.03, 2)), "short_pct_otm": 0.05, "dte": 30}
    elif ctx.iv_rank <= ivl:
        return {"type": "bull_call_debit_spread", "width": max(2.0, round(ctx.price * 0.03, 2)), "long_pct_itm": 0.02, "dte": 45}
    else:
        return {"type": "bull_put_credit_spread", "width": max(1.0, round(ctx.price * 0.02, 2)), "short_pct_otm": 0.04, "dte": 30}
