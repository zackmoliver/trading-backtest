AutoTrader-AI (bootstrapped)

Run in order (after activating your venv):
  pip install -r requirements.txt

  python build_dataset.py ^
    --bars ..\data\bars_sample.csv ^
    --trades ..\runs\24mo\trades.csv ^
    --scores ..\runs\24mo\scorecards.csv ^
    --out data\dataset.parquet

  python train_meta.py --data data\dataset.parquet --out models\autotrader_v1

  python evaluate_walkforward.py --data data\dataset.parquet --model_dir models\autotrader_v1 --out reports\wf_v1

Test:
  python test_policy.py
