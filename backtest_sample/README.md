# Backtest sample data (AAPL/MSFT)

Quickstart:
```
cd backtest
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# copy the `data/` folder from this package into backtest/
python pipeline.py --config config.example.yaml   --universe-file universe_sample.csv   --start 2024-01-03 --end 2024-08-01   --outdir runs/demo
```
