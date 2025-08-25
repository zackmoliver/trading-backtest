from __future__ import annotations
from dataclasses import dataclass

@dataclass
class Spread:
    short: float
    long: float
    width: float

def pick_bull_put(price: float, width: float, short_pct_otm: float) -> Spread:
    k_short = round(price * (1 - short_pct_otm), 2)
    k_long = round(k_short - width, 2)
    return Spread(short=k_short, long=k_long, width=width)

def pick_bull_call(price: float, width: float, long_pct_itm: float) -> Spread:
    k_long = round(price * (1 - long_pct_itm), 2)
    k_short = round(k_long + width, 2)
    return Spread(short=k_short, long=k_long, width=width)
