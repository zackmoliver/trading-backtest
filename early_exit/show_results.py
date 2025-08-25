import json

# Load detailed overall stats
with open(r"..\runs\24mo_early\report\overall.json") as f:
    overall = json.load(f)
print("\n=== Overall Results ===")
print(json.dumps(overall, indent=2))

# Load quick delta metrics
with open(r"..\runs\24mo_early\compare_metrics.json") as f:
    compare = json.load(f)
print("\n=== Quick Deltas ===")
print(json.dumps(compare, indent=2))
