import pandas as pd
import matplotlib.pyplot as plt

def main(path="reports/wf_v1/walkforward_curves.csv"):
    df = pd.read_csv(path)
    plt.figure(figsize=(10,6))
    for c in df.columns:
        if c.startswith("curve"):
            plt.plot(df[c], alpha=0.8, label=c)
    plt.title("Walk-Forward Curves")
    plt.xlabel("t")
    plt.ylabel("Equity (arb)")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
