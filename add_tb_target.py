from pathlib import Path
import numpy as np
import pandas as pd

PANEL_CSV = Path("data/daily_panel.csv")
HORIZON = 5
TP_MULT = 1.5
SL_MULT = 1.0

df = pd.read_csv(PANEL_CSV)
df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
df = df.dropna(subset=["timestamp", "Close", "High", "Low"]).sort_values(["ticker", "timestamp"])

out = []
for tkr, g in df.groupby("ticker", sort=False):
    g = g.sort_values("timestamp").copy()
    c = g["Close"].to_numpy(dtype=np.float64)
    h = g["High"].to_numpy(dtype=np.float64)
    l = g["Low"].to_numpy(dtype=np.float64)

    prev_c = np.roll(c, 1)
    prev_c[0] = c[0]
    tr = np.maximum.reduce([h - l, np.abs(h - prev_c), np.abs(l - prev_c)])
    atr = pd.Series(tr).rolling(14, min_periods=5).mean().to_numpy(dtype=np.float64)

    n = len(g)
    tb = np.full(n, np.nan, dtype=np.float32)
    for i in range(n - HORIZON):
        c0, a0 = c[i], atr[i]
        if not (np.isfinite(c0) and np.isfinite(a0) and a0 > 0):
            continue
        pad = max(0.08 * a0, 0.004 * c0)
        up = c0 + TP_MULT * a0 + pad
        dn = c0 - SL_MULT * a0 - pad
        hit = np.nan
        for j in range(1, HORIZON + 1):
            if h[i + j] >= up:
                hit = 1.0
                break
            if l[i + j] <= dn:
                hit = 0.0
                break
        if np.isnan(hit):
            diff = c[i + HORIZON] - c0
            if abs(diff) >= max(0.40 * a0, pad):
                hit = 1.0 if diff > 0 else 0.0
        if np.isfinite(hit):
            tb[i] = np.float32(hit)

    g["target_tb"] = tb
    out.append(g)

res = pd.concat(out, ignore_index=True).sort_values(["timestamp", "ticker"])
res.to_csv(PANEL_CSV, index=False)
print(f"[OK] Updated {PANEL_CSV} with target_tb (non-null: {res['target_tb'].notna().sum()}/{len(res)})")
