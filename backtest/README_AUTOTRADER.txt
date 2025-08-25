AUTOTRADER AI (v2) — Ready for HPO + GBMs

What’s included
├─ backtest/
│  ├─ autotrader_ai/
│  │  ├─ build_dataset.py
│  │  ├─ train_meta.py            (RandomForest / XGBoost / LightGBM, Optuna HPO)
│  │  ├─ evaluate_walkforward.py
│  │  ├─ inference/policy_infer.py
│  │  ├─ features/ta_features.py  (Fibonacci confluence, candlesticks, indicator bundle)
│  │  ├─ train_ai.bat             (one-click: dataset → train → eval → sample recommend)
│  │  ├─ install_parquet_engine.bat
│  ├─ run_everything.bat          (orchestrates pipeline + AI; needs your pipeline.py)
│  ├─ config.example.yaml
│  ├─ universe_sample.csv
│  └─ data/bars_sample.csv
└─ (models/, reports/, runs/ placeholders)

Quick start (Windows, Command Prompt)
-------------------------------------
1) Ensure your backtest produced:
     backtest\runs\6mo_ai\trades.csv
     backtest\runs\6mo_ai\scorecards.csv
   (or change paths in train_ai.bat)

2) Train & evaluate (one click):
     cd backtest\autotrader_ai
     ..\.venv\Scripts\activate   (or)  C:\Users\<you>\...\backtest\.venv\Scripts\activate
     train_ai.bat

   The batch will:
     - Build dataset.parquet (merging bars+trades+scores with TA features)
     - Install pyarrow/xgboost/lightgbm/optuna if missing
     - Train with Optuna HPO (30 trials) using 'auto' model (LightGBM→XGBoost→RF fallback)
     - Evaluate walk-forward
     - Print a sample recommendation

3) Use in app:
     Load autotrader_ai\models\autotrader_v1\policy.pkl and call
     inference.policy_infer.recommend(policy, feature_dict)

Notes
-----
* Feature set includes: EMA20/50/200, RSI14, MACD/Signal/Hist, Bollinger width,
  ATR14, Fibonacci confluence (120-day), simple candlestick/structure signals
  (golden_cross, higher_highs_5, higher_lows_5, body_ratio), and indicator_conf.
* Training drops label-leakage columns (pnl, entry, credit, etc.).
* Optuna HPO tunes the model; you can increase trials in train_ai.bat.
* Switch models via --model {auto, rf, xgb, lgbm}.