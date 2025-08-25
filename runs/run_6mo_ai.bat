@echo off
cd /d C:\Users\zackm\trading-backtest\backtest
.venv\Scripts\activate
python pipeline.py --config config.example.yaml ^
  --universe-file universe_sample.csv ^
  --start 2024-08-01 --end 2025-01-31 ^
  --outdir runs\6mo_ai
pause
