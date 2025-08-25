from inference.policy_infer import load_policy, recommend
pol = load_policy(r"models\autotrader_v1")
feature = {
  "ret1": 0.004, "ret5": 0.02, "ret20": 0.07,
  "vol20": 0.015, "ema20": 184.5, "ema50": 180.2, "ema200": 165.0,
  "above_ema50": 1, "iv_rank": 0.55
}
print(recommend(pol, feature, iv_rank=0.55, price=185.0))
