# verify_autotrader_setup.py
import os, json, sys

ROOT = os.path.dirname(__file__)
paths = {
    "dataset": os.path.join(ROOT, "data", "dataset.parquet"),
    "model_dir": os.path.join(ROOT, "models", "autotrader_v1"),
    "policy": os.path.join(ROOT, "models", "autotrader_v1", "policy.pkl"),
    "bars": os.path.join(ROOT, "..", "data", "bars_sample.csv"),
    "trades": os.path.join(ROOT, "..", "runs", "24mo", "trades.csv"),
    "scores": os.path.join(ROOT, "..", "runs", "24mo", "scorecards.csv"),
}

def info(p):
    exists = os.path.exists(p)
    size = os.path.getsize(p) if exists and os.path.isfile(p) else 0
    return {"exists": exists, "size_bytes": size}

report = {k: info(v) for k, v in paths.items()}
print(json.dumps(report, indent=2))

# Create missing dirs
os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
os.makedirs(os.path.join(ROOT, "models", "autotrader_v1"), exist_ok=True)
os.makedirs(os.path.join(ROOT, "reports", "wf_v1"), exist_ok=True)
