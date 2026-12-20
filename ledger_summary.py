import pandas as pd

df = pd.read_csv("validation_ledger.csv")
df["w"] = df["result"].astype(str).str.upper().str.contains("WON|WIN|HIT TGT")
summary = df.groupby("ticker").agg(
    trades=("w", "size"),
    win_rate=("w", lambda x: round(x.mean() * 100, 1)),
    total_pnl=("pnl", "sum"),
)
print(summary.to_string())
