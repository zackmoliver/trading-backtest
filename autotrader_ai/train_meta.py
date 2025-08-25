import argparse, os, json, joblib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, mean_squared_error

# ----------------------------------------------------
# Parse command line arguments
# ----------------------------------------------------
def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to dataset.parquet")
    ap.add_argument("--out", required=True, help="Output directory for model")
    ap.add_argument("--test_size", type=float, default=0.2, help="Proportion of test split")
    ap.add_argument("--random_state", type=int, default=42, help="Random seed for reproducibility")
    ap.add_argument("--model", type=str, default="auto", help="Model type (auto, rf, lightgbm, xgboost)")
    ap.add_argument("--optuna-trials", type=int, default=30, help="Number of Optuna trials for tuning")
    return ap.parse_args()

# ----------------------------------------------------
# Build feature/label matrices
# ----------------------------------------------------
def build_xy(df: pd.DataFrame):
    # Pre-trade feature whitelist to avoid label leakage
    allowed = [
        "sub_momentum","sub_trend","sub_earnings","sub_options_iv","sub_sentiment","sub_sector",
        "score","price","iv_rank","earnings_in_days",
        "ema20","ema50","ema200","rsi14","macd","macd_sig","macd_hist","bb_width","atr14",
        "fib_conf","golden_cross","higher_highs_5","higher_lows_5","body_ratio","indicator_conf",
        "open_date_norm"
    ]

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    use_cols = [c for c in allowed if c in num_cols]

    if len(use_cols) < 5:
        raise ValueError(f"Too few usable features found. Check dataset. Found: {use_cols}")

    Xdf = df[use_cols].fillna(0.0)
    cols = Xdf.columns.tolist()
    X = Xdf.values

    y_win = df["label_win"].astype(int).values
    y_pnl = df["label_pnl"].astype(float).values

    return X, y_win, y_pnl, cols

# ----------------------------------------------------
# Main training routine
# ----------------------------------------------------
def main():
    args = parse()

    # Load data
    df = pd.read_parquet(args.data)
    X, y_win, y_pnl, cols = build_xy(df)

    # Train/test split
    Xtr, Xte, yw_tr, yw_te, yp_tr, yp_te = train_test_split(
        X, y_win, y_pnl,
        test_size=args.test_size,
        random_state=args.random_state
    )

    # Classifier for win probability
    clf_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=5,
            random_state=args.random_state
        ))
    ])
    clf_pipe.fit(Xtr, yw_tr)
    auc = roc_auc_score(yw_te, clf_pipe.predict_proba(Xte)[:, 1])

    # Regressor for expected pnl
    reg_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestRegressor(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=5,
            random_state=args.random_state
        ))
    ])
    reg_pipe.fit(Xtr, yp_tr)
    rmse = np.sqrt(mean_squared_error(yp_te, reg_pipe.predict(Xte)))

    # Metrics
    metrics = {
        "n_rows": len(X),
        "n_features": len(cols),
        "classifier": {"auc": float(auc)},
        "regressor": {"rmse": float(rmse)},
        "features": cols
    }
    print(f"Saved policy to: {os.path.join(args.out, 'policy.pkl')}")
    print("Metrics:", json.dumps(metrics, indent=2))

    # Save the policy
    os.makedirs(args.out, exist_ok=True)
    joblib.dump({
        "clf": clf_pipe,
        "reg": reg_pipe,
        "cols": cols
    }, os.path.join(args.out, "policy.pkl"))

if __name__ == "__main__":
    main()
