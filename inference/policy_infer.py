import os
import joblib
import numpy as np
from typing import Tuple, List, Union, Dict, Any

def load_policy(path: str):
    if path.endswith(".pkl"):
        return joblib.load(path)
    return joblib.load(path.rstrip("/\\") + os.sep + "policy.pkl")

def _get_components(pol: Dict[str, Any]) -> Tuple[Any, Any, List[str]]:
    clf = pol.get("classifier") or pol.get("clf")
    reg = pol.get("regressor") or pol.get("reg")
    cols = pol.get("feature_names") or pol.get("cols")
    if clf is None or reg is None or cols is None:
        raise KeyError("Model bundle missing expected keys (classifier/regressor/feature_names).")
    return clf, reg, list(cols)

def _vectorize(feat: Dict[str, float], cols: List[str]) -> np.ndarray:
    x = np.zeros(len(cols), dtype=np.float32)
    for i, c in enumerate(cols):
        try:
            x[i] = float(feat.get(c, 0.0))
        except Exception:
            x[i] = 0.0
    return x.reshape(1, -1)

def recommend(policy_or_path: Union[dict, str], feat: Dict[str, float], iv_rank: float = None, price: float = None) -> Dict[str, Any]:
    pol = load_policy(policy_or_path) if isinstance(policy_or_path, (str, bytes)) else policy_or_path
    clf, reg, cols = _get_components(pol)
    X = _vectorize(feat, cols)

    try:
        win_p = float(clf.predict_proba(X)[0, 1])
    except Exception:
        pred = clf.predict(X)
        win_p = float(pred[0]) if hasattr(pred, "__len__") else float(pred)

    exp_pnl = float(reg.predict(X)[0])
    utility = exp_pnl * (0.5 + 0.5 * win_p)

    iv = feat.get("iv_rank", iv_rank if iv_rank is not None else 0.5)
    strategy = "bull-put-credit-spread" if iv >= 0.5 else "bull-call-debit-spread"
    params = {"dte": 45, "width": 2.0}

    return {
        "strategy": strategy,
        "params": params,
        "score": win_p,
        "exp_pnl": exp_pnl,
        "utility": utility,
        "used_features": cols[:20] + (["..."] if len(cols) > 20 else [])
    }
