@echo off
setlocal
cd /d C:\Users\zackm\trading-backtest\backtest

REM activate venv
call .venv\Scripts\activate || (
  echo *** Could not activate venv. Make sure .venv exists under backtest. ***
  exit /b 1
)

cd autotrader_ai

echo === Verify inputs ===
if not exist "..\data\bars_sample.csv" (
  echo *** Missing ..\data\bars_sample.csv ***
  exit /b 1
)
if not exist "..\runs\24mo\trades.csv" (
  echo *** Missing ..\runs\24mo\trades.csv ***
  exit /b 1
)
if not exist "..\runs\24mo\scorecards.csv" (
  echo *** Missing ..\runs\24mo\scorecards.csv ***
  exit /b 1
)

echo === Build dataset ===
python build_dataset.py --bars ..\data\bars_sample.csv --trades ..\runs\24mo\trades.csv --scores ..\runs\24mo\scorecards.csv --out data\dataset.parquet || goto :err

echo === Train policy ===
python train_meta.py --data data\dataset.parquet --out models\autotrader_v1 || goto :err

echo === Walk-forward eval ===
python evaluate_walkforward.py --data data\dataset.parquet --model_dir models\autotrader_v1 --out reports\wf_v1 || goto :err

echo === Test inference ===
python test_policy.py || goto :err

echo === DONE ===
exit /b 0

:err
echo.
echo *** ERROR detected. Scroll up for the first error message. ***
exit /b 1
