import os, sys, importlib, json
from pathlib import Path

REQUIRED = [
    ("..\\runs\\6mo_ai\\trades.csv", "backtest trades"),
    ("..\\runs\\6mo_ai\\scorecards.csv", "backtest scorecards"),
    ("..\\data\\bars_sample.csv", "bars sample"),
]

def main():
    ok = True
    for p, desc in REQUIRED:
        if not os.path.exists(p):
            print(f"[MISS] {desc} missing at {p}")
            ok = False
        else:
            print(f"[OK] {desc} found: {p}")
    try:
        import pandas, numpy, joblib
        print("[OK] Core packages present")
    except Exception as e:
        print("[MISS] Core packages error:", e); ok=False

    # quick import test
    try:
        import features.ta_features as ta
        print("[OK] features.ta_features import")
    except Exception as e:
        print("[MISS] features.ta_features failed:", e); ok=False

    # synthetic inference if policy exists
    if os.path.exists("models/autotrader_v1/policy.pkl"):
        try:
            from inference.policy_infer import load_policy, recommend
            pol = load_policy("models/autotrader_v1")
            feat = {"ema20":185,"ema50":180,"ema200":170,"rsi14":55,"macd":0.3,"macd_sig":0.2,"macd_hist":0.1,
                    "bb_width":0.03,"atr14":2.0,"fib_conf":0.6,"higher_highs_5":0.6,"higher_lows_5":0.6,
                    "body_ratio":0.4,"indicator_conf":0.7,"iv_rank":0.5,"price":185,"open_date_norm":1.7e9,
                    "score":0.6,"sub_momentum":0.6,"sub_trend":0.6,"sub_earnings":0.5,"sub_options_iv":0.5,
                    "sub_sentiment":0.5,"sub_sector":0.5}
            idea = recommend(pol, feat, iv_rank=0.55, price=185.0)
            print("[OK] Inference sample:", idea)
        except Exception as e:
            print("[MISS] Inference failed:", e); ok=False
    else:
        print("[INFO] No policy.pkl yet; train first.")

    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
