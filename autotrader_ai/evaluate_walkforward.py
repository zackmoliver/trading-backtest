import argparse, os, json
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--out", required=True)
    return ap.parse_args()

def main():
    a = parse()
    df = pd.read_parquet(a.data).sort_values("open_date_norm")
    pol = joblib.load(os.path.join(a.model_dir, "policy.pkl"))

    # Backward/forward key compatibility
    clf = pol.get("clf") or pol.get("classifier")
    reg = pol.get("reg") or pol.get("regressor")
    cols = pol.get("cols") or pol.get("feature_names")

    if clf is None or reg is None or cols is None:
        raise KeyError("Model bundle missing expected keys (classifier/regressor/feature_names). Re-train with updated train_meta.py.")

    # Simple 3-fold walk: split by time
    n = len(df)
    if n < 90:
        # tiny dataset fallback: single split
        splits = [(int(n*0.7), n)]
    else:
        splits = [
            (int(n*0.60), int(n*0.70)),
            (int(n*0.70), int(n*0.85)),
            (int(n*0.85), n),
        ]

    curves = []
    for i, (start, end) in enumerate(splits, 1):
        tr = df.iloc[:start].copy()
        te = df.iloc[start:end].copy()
        if tr.empty or te.empty:
            continue

        Xtr = tr[cols].fillna(0.0).values
        Xte = te[cols].fillna(0.0).values

        clf.fit(Xtr, tr["label_win"].astype(int).values)
        reg.fit(Xtr, tr["label_pnl"].astype(float).values)

        # Predict expected pnl; simulate cumulative equity
        exp = reg.predict(Xte)
        equity = exp.cumsum()
        curves.append(pd.DataFrame({"t": np.arange(len(equity)), f"curve{i}": equity}))

    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)

    if curves:
        out = curves[0]
        for k in curves[1:]:
            out = out.merge(k, on="t", how="outer")
        out.to_csv(outdir / "walkforward_curves.csv", index=False)

    # Minimal metrics
    metrics = {
        "rows": int(len(df)),
        "splits": len(splits),
        "feature_count": int(len(cols)),
    }
    with open(outdir / "wf_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Wrote:", outdir / "walkforward_curves.csv")
    print("Metrics:", json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
