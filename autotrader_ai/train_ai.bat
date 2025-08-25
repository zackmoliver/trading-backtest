@echo off
setlocal enabledelayedexpansion

REM === Paths ===
set ROOT=%~dp0
set ROOT=%ROOT:~0,-1%
cd /d "%ROOT%"
REM ROOT points to ...\backtest\autotrader_ai

REM === Activate venv ===
if exist "..\.venv\Scripts\activate" (
  call "..\.venv\Scripts\activate"
) else (
  echo [ERROR] Virtualenv not found at ..\.venv\Scripts\activate
  echo Create it first: python -m venv ..\.venv
  exit /b 1
)

REM === Ensure required packages (parquet + ML + utils) ===
echo.
echo [INFO] Installing/refreshing dependencies...
pip install --upgrade pip >nul
pip install --quiet pyarrow pandas numpy scikit-learn joblib python-dateutil tqdm xgboost lightgbm optuna

REM === Check backtest outputs exist ===
if not exist "..\runs\6mo_ai\trades.csv" (
  echo.
  echo [ERROR] ..\runs\6mo_ai\trades.csv not found.
  echo Run the 6-month backtest first:
  echo   cd /d C:\Users\zackm\trading-backtest\backtest
  echo   .venv\Scripts\activate
  echo   python pipeline.py --config config.example.yaml ^
        --universe-file universe_sample.csv ^
        --start 2024-08-01 --end 2025-01-31 ^
        --outdir runs\6mo_ai
  exit /b 1
)
if not exist "..\runs\6mo_ai\scorecards.csv" (
  echo.
  echo [ERROR] ..\runs\6mo_ai\scorecards.csv not found. Run backtest first.
  exit /b 1
)

REM === Ensure bars file exists (starter file) ===
if not exist "..\data\bars_sample.csv" (
  echo.
  echo [ERROR] ..\data\bars_sample.csv missing. Place your OHLCV bars CSV there.
  exit /b 1
)

REM === Build dataset (adds Fib, indicator bundle, patterns) ===
echo.
echo [INFO] Building dataset.parquet ...
if not exist "data" mkdir "data"
python build_dataset.py --bars ..\data\bars_sample.csv ^
  --trades ..\runs\6mo_ai\trades.csv ^
  --scores ..\runs\6mo_ai\scorecards.csv ^
  --out data\dataset.parquet
if errorlevel 1 (
  echo [ERROR] build_dataset.py failed.
  exit /b 1
)

REM === Train policy (auto picks LightGBM->XGBoost->RF, Optuna HPO enabled) ===
echo.
echo [INFO] Training model -> models\autotrader_v1 ...
if not exist "models" mkdir "models"
python train_meta.py --data data\dataset.parquet --out models\autotrader_v1 --model auto --optuna-trials 30
if errorlevel 1 (
  echo [ERROR] Training failed.
  exit /b 1
)

REM === Walk-forward evaluation ===
echo.
echo [INFO] Evaluating walk-forward -> reports\wf_v1 ...
if not exist "reports" mkdir "reports"
python evaluate_walkforward.py --data data\dataset.parquet --model_dir models\autotrader_v1 --out reports\wf_v1
if errorlevel 1 (
  echo [WARN] Evaluation failed (you can still use the policy if policy.pkl exists).
)

REM === Quick sanity recommendation (no here-doc; use -c) ===
echo.
echo [INFO] Sample recommendation using trained policy ...
python -c "from inference.policy_infer import load_policy,recommend; pol=load_policy(r'models\\autotrader_v1'); feat={'ret1':0.003,'ret5':0.015,'ret20':0.06,'iv_rank':0.55,'price':185.0,'ema20':184.5,'ema50':180.2,'ema200':165.0,'rsi14':58,'macd':0.3,'macd_hist':0.1,'bb_width':0.04,'atr14':2.1,'fib_conf':0.62,'indicator_conf':0.75,'momentum':70,'trend':68,'earnings':60,'options_iv':55,'sentiment':58,'sector':50}; print(recommend(pol,feat))"

echo.
echo [DONE] Train/Eval complete. See:
echo   models\autotrader_v1\policy.pkl
echo   reports\wf_v1\
exit /b 0
