@echo off
cd /d C:\Users\zackm\trading-backtest\backtest
.venv\Scripts\activate
python pipeline.py --config config.example.yaml ^
  --universe-file universe_sample.csv ^
  --start 2023-01-03 --end 2025-01-31 ^
  --outdir runs\24mo_ai
pause
