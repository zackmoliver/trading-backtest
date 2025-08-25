import pandas as pd
df = pd.read_parquet("data/dataset.parquet")
print("Rows:", len(df))
print("label_win counts:\n", df["label_win"].value_counts(dropna=False))
