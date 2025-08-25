import argparse, os, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, mean_squared_error

# Optional heavy deps
try:
    import lightgbm as lgb
except Exception:
    lgb = None
try:
    import optuna
except Exception:
    optuna = None

def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--random_state", type=int, default=42)
    ap.add_argument("--model", choices=["rf","lgbm","auto"], default="auto")
    ap.add_argument("--optuna-trials", type=int, default=0)
    return ap.parse_args()

def build_xy(df: pd.DataFrame):
    # Drop IDs, dates, text, and realized-outcome leakage
    drop_cols = {
        "symbol","strategy","recommended_strategy","open_date","close_date",
        "label_win","label_pnl",
        "pnl","entry","credit","debit","max_profit","max_risk","breakeven","pop"
    }
    Xdf = df.select_dtypes(include=["number"]).copy()
    for c in list(drop_cols):
        if c in Xdf.columns:
            Xdf.drop(columns=[c], inplace=True)
    Xdf = Xdf.fillna(0.0)

    X = Xdf.values
    cols = list(Xdf.columns)
    y_win = df["label_win"].astype(int).values if "label_win" in df.columns else None
    y_pnl = df["label_pnl"].astype(float).values if "label_pnl" in df.columns else None
    return X, y_win, y_pnl, cols

def choose_models(n_rows, choice):
    if choice == "rf":
        clf = Pipeline([("sc", StandardScaler(with_mean=False)), ("rf", RandomForestClassifier(n_estimators=300, random_state=42))])
        reg = Pipeline([("sc", StandardScaler(with_mean=False)), ("rf", RandomForestRegressor(n_estimators=300, random_state=42))])
        return clf, reg
    if choice == "lgbm" and lgb is not None:
        clf = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, random_state=42)
        reg = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, random_state=42)
        return clf, reg
    # auto
    if n_rows < 300 or lgb is None:
        return choose_models(n_rows, "rf")
    return choose_models(n_rows, "lgbm")

def tune_lgbm(Xtr, Xte, yw_tr, yw_te, yp_tr, yp_te):
    if optuna is None or lgb is None:
        return None, None
    def tune_clf(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 200, 800),
            num_leaves=trial.suggest_int("num_leaves", 15, 63),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 10, 100),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
            random_state=42
        )
        m = lgb.LGBMClassifier(**params)
        m.fit(Xtr, yw_tr)
        p = m.predict_proba(Xte)[:,1]
        return roc_auc_score(yw_te, p)

    def tune_reg(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 200, 800),
            num_leaves=trial.suggest_int("num_leaves", 15, 63),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 10, 100),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
            random_state=42
        )
        m = lgb.LGBMRegressor(**params)
        m.fit(Xtr, yp_tr)
        pred = m.predict(Xte)
        rmse = mean_squared_error(yp_te, pred, squared=False)
        return -rmse  # maximize -RMSE

    study_c = optuna.create_study(direction="maximize")
    study_r = optuna.create_study(direction="maximize")
    study_c.optimize(tune_clf, n_trials=30, show_progress_bar=False)
    study_r.optimize(tune_reg, n_trials=30, show_progress_bar=False)

    best_clf = lgb.LGBMClassifier(**study_c.best_params)
    best_reg = lgb.LGBMRegressor(**study_r.best_params)
    best_clf.fit(Xtr, yw_tr)
    best_reg.fit(Xtr, yp_tr)
    return best_clf, best_reg

def main():
    a = parse()
    df = pd.read_parquet(a.data)
    X, y_win, y_pnl, cols = build_xy(df)
    if X.shape[0] < 40:
        print("[ERROR] Dataset too small:", X.shape)
        raise SystemExit(1)

    Xtr, Xte, yw_tr, yw_te, yp_tr, yp_te = train_test_split(
        X, y_win, y_pnl, test_size=a.test_size, random_state=a.random_state, shuffle=False
    )

    clf, reg = choose_models(len(df), a.model)

    # Optional Optuna if requested and available and using LGBM
    if a.model in ("lgbm","auto") and a.optuna_trials > 0 and optuna is not None and lgb is not None:
        tuned = tune_lgbm(Xtr, Xte, yw_tr, yw_te, yp_tr, yp_te)
        if tuned != (None, None):
            clf, reg = tuned

    clf.fit(Xtr, yw_tr)
    reg.fit(Xtr, yp_tr)

    auc = roc_auc_score(yw_te, clf.predict_proba(Xte)[:,1])
    rmse = mean_squared_error(yp_te, reg.predict(Xte), squared=False)

    outdir = a.out.rstrip("/\\")
    Path(outdir).mkdir(parents=True, exist_ok=True)

    policy = {"clf": clf, "reg": reg, "cols": cols}
    joblib.dump(policy, os.path.join(outdir, "policy.pkl"))

    metrics = {
        "n_rows": int(len(df)),
        "n_features": int(len(cols)),
        "classifier": {"auc": float(auc)},
        "regressor": {"rmse": float(rmse)},
        "features": cols,
    }
    with open(os.path.join(outdir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("Saved policy to:", os.path.join(outdir, "policy.pkl"))
    print("Metrics:", json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
