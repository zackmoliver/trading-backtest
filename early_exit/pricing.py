import math

def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def _norm_pdf(x: float) -> float:
    return (1.0 / math.sqrt(2.0 * math.pi)) * math.exp(-0.5 * x * x)

def bs_call_put(S: float, K: float, T: float, r: float, sigma: float):
    """Return (call, put) prices using Black–Scholes. T in years."""
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        # expiry or degenerate -> intrinsic
        call = max(0.0, S - K)
        put = max(0.0, K - S)
        return call, put
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    call = S * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2)
    put = K * math.exp(-r * T) * _norm_cdf(-d2) - S * _norm_cdf(-d1)
    return call, put
