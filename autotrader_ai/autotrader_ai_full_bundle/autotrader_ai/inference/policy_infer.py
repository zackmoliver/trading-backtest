import joblib, numpy as np
import pandas as pd

def load_policy(path: str):
    return joblib.load(path if path.endswith(".pkl") else (path.rstrip("/\\") + "/policy.pkl"))

def recommend(pol, features: dict, iv_rank: float, price: float):
    cols = pol["cols"]
    x = pd.DataFrame([{c: features.get(c, 0.0) for c in cols}])
    win_prob = float(pol["clf"].predict_proba(x)[:,1])
    exp_pnl  = float(pol["reg"].predict(x)[0])

    # simple policy: prefer credit spreads when IV high, debit when IV low
    if iv_rank >= 0.5:
        return {"strategy":"bull-put-credit-spread","params":{"dte":45,"width":2.0,"credit_hint":round(0.3*200,2)},
                "score": win_prob, "exp_pnl": exp_pnl}
    else:
        return {"strategy":"bull-call-debit-spread","params":{"dte":45,"width":2.0,"debit_hint":round(0.45*200,2)},
                "score": win_prob, "exp_pnl": exp_pnl}
