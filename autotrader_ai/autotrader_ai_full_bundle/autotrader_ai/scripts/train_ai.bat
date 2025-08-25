@echo off
setlocal enabledelayedexpansion

REM paths
set ROOT=%~dp0
cd /d "%ROOT%\.."

REM Ensure venv
if not exist "..\.venv\Scripts\python.exe" (
  echo [INFO] Creating virtualenv...
  python -m venv ..\.venv || goto :err
)
call ..\.venv\Scripts\activate || goto :err

echo [INFO] Installing deps...
pip install --quiet --upgrade pip
pip install --quiet pyarrow pandas numpy scikit-learn joblib python-dateutil tqdm matplotlib
pip install --quiet lightgbm optuna || echo [WARN] LightGBM/Optuna optional

REM Paths
set TRADES=..\runs\6mo_ai\trades.csv
set SCORES=..\runs\6mo_ai\scorecards.csv
set BARS=..\data\bars_sample.csv

if not exist "%TRADES%" echo [ERROR] Missing %TRADES% & goto :err
if not exist "%SCORES%" echo [ERROR] Missing %SCORES% & goto :err
if not exist "%BARS%" echo [ERROR] Missing %BARS% & goto :err

echo [INFO] Building dataset...
python build_dataset.py --bars "%BARS%" --trades "%TRADES%" --scores "%SCORES%" --out data\dataset.parquet || goto :err

echo [INFO] Training model...
python train_meta.py --data data\dataset.parquet --out models\autotrader_v1 --model auto --optuna-trials 0 || goto :err

echo [INFO] Walk-forward (uses your existing evaluator)...
if exist ..\evaluate_walkforward.py (
  if not exist reports mkdir reports
  python ..\evaluate_walkforward.py --data data\dataset.parquet --model_dir models\autotrader_v1 --out reports\wf_v1
) else (
  echo [WARN] ..\evaluate_walkforward.py not found; skipping WF.
)

echo [INFO] Diagnostics...
python diagnostics\failure_analysis.py

echo [DONE] Model at models\autotrader_v1\policy.pkl
exit /b 0

:err
echo [FAILED] See messages above.
exit /b 1
