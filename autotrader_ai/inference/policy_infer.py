# autotrader_ai/inference/policy_infer.py
import os, joblib
import numpy as np
import pandas as pd

def load_policy(path: str):
    """Load saved policy.pkl (dict with clf, reg, cols)."""
    pkl = path if path.endswith(".pkl") else (path.rstrip("/\\") + "/policy.pkl")
    return joblib.load(pkl)

def _row_to_df(row: dict, cols: list[str]) -> pd.DataFrame:
    """Build a 1-row DataFrame in the exact training column order."""
    data = {c: row.get(c, 0.0) for c in cols}
    return pd.DataFrame([data], columns=cols)

def recommend(pol, feature_row: dict, iv_rank: float = None, price: float = None):
    """
    Return a simple recommendation dict based on classifier prob + regressed pnl.
    `feature_row` should contain the same (pre-trade) inputs used to train.
    """
    cols = pol["cols"]
    X = _row_to_df(feature_row, cols)

    clf = pol["clf"]
    reg = pol["reg"]

    # Score of "win probability"
    try:
        proba = float(clf.predict_proba(X)[:, 1][0])
    except Exception:
        pred = clf.predict(X)
        proba = float(pred[0]) if np.ndim(pred) else float(pred)

    exp_pnl = float(reg.predict(X)[0])

    # Toy policy mapping based on probability, iv, and price (customize as needed)
    iv = iv_rank if iv_rank is not None else float(feature_row.get("iv_rank", 0.5))
    px = price if price is not None else float(feature_row.get("price", 100.0))

    idea = {"strategy": "no-trade", "params": {}, "score": proba, "exp_pnl": exp_pnl, "utility": proba * max(exp_pnl, 0)}

    # Example simple logic:
    # - If prob high and IV high -> sell credit spread (bull-put example)
    # - If prob high and IV low  -> buy debit spread (bull-call example)
    # - Else no-trade
    if proba >= 0.6:
        if iv >= 0.5:
            idea["strategy"] = "bull-put-credit-spread"
            idea["params"] = {"dte": 45, "width": 2.0}
        else:
            idea["strategy"] = "bull-call-debit-spread"
            idea["params"] = {"dte": 45, "width": 2.0}

    return idea
