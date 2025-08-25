@echo off
setlocal enabledelayedexpansion
set START=2024-08-01
set END=2025-01-31
set UNIVERSE=universe_sample.csv
set OUTFOLDER=runs\6mo_ai

cd /d %~dp0

if not exist ".venv\Scripts\activate" (
  py -m venv .venv || python -m venv .venv
)
call .venv\Scripts\activate

pip install -q --upgrade pip
pip install -q pandas numpy scikit-learn joblib pyarrow python-dateutil tqdm xgboost optuna lightgbm

if not exist "%OUTFOLDER%\trades.csv" (
  if not exist "pipeline.py" (
    echo [ERROR] pipeline.py not found. Place your backtest pipeline here or run it manually.
    exit /b 2
  )
  python pipeline.py --config config.example.yaml --universe-file %UNIVERSE% --start %START% --end %END% --outdir %OUTFOLDER% || goto :err
)

if not exist "data\bars_sample.csv" (
  echo [ERROR] Missing data\bars_sample.csv
  exit /b 2
)

cd autotrader_ai
python build_dataset.py --bars ..\data\bars_sample.csv --trades ..\%OUTFOLDER%\trades.csv --scores ..\%OUTFOLDER%\scorecards.csv --out data\dataset.parquet || goto :err
python train_meta.py --data data\dataset.parquet --out models\autotrader_v1 --model auto --optuna-trials 30 || goto :err
python evaluate_walkforward.py --data data\dataset.parquet --model_dir models\autotrader_v1 --out reports\wf_v1
echo [DONE] See models\autotrader_v1 and reports\wf_v1
exit /b 0

:err
echo [ERROR] A step failed.
exit /b 1
