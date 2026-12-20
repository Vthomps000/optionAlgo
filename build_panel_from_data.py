import re
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path("data")
OUT_CSV = DATA_DIR / "intraday_panel.csv"

def extract_ticker(name: str) -> str:
    m = re.match(r"^([a-z0-9]+)_ext_hours_intraday", name.lower())
    return m.group(1).upper() if m else "UNKNOWN"

frames = []
for f in sorted(DATA_DIR.glob("*_ext_hours_intraday*.csv")):
    if f.stat().st_size < 100:
        continue
    try:
        df = pd.read_csv(f)
    except Exception:
        continue
    if "timestamp" not in df.columns or "Close" not in df.columns or df.empty:
        continue
    df["ticker"] = extract_ticker(f.name)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp", "Close"])
    frames.append(df[["timestamp", "ticker", "Open", "High", "Low", "Close", "Volume"]])

if not frames:
    raise SystemExit("No valid *_ext_hours_intraday*.csv files found in data/")

all_df = pd.concat(frames, ignore_index=True)
all_df = all_df.drop_duplicates(subset=["ticker", "timestamp"]).sort_values(["ticker", "timestamp"])

out_parts = []
horizon = 5
for tkr, g in all_df.groupby("ticker", sort=False):
    g = g.sort_values("timestamp").copy()
    c = g["Close"].astype(np.float32)
    h = g["High"].astype(np.float32)
    l = g["Low"].astype(np.float32)
    v = g["Volume"].astype(np.float32).replace(0, np.nan)

    g["ret1"] = c.pct_change(1)
    g["ret3"] = c.pct_change(3)
    g["ret5"] = c.pct_change(5)
    g["ret10"] = c.pct_change(10)
    g["hl_range"] = (h - l) / c.replace(0, np.nan)
    g["vol_10d"] = g["ret1"].rolling(10).std()
    g["vol_chg"] = v.pct_change(1).clip(-5, 5)
    g["sma10_ratio"] = c / c.rolling(10).mean() - 1.0
    g["sma50_ratio"] = c / c.rolling(50).mean() - 1.0
    ema9 = c.ewm(span=9, adjust=False).mean()
    ema21 = c.ewm(span=21, adjust=False).mean()
    g["ema9_21_ratio"] = ema9 / ema21 - 1.0
    g["macd_hist_pct"] = (ema9 - ema21) / c.replace(0, np.nan)
    g["atr_pct"] = (h - l).rolling(14).mean() / c.replace(0, np.nan)
    bb_std = c.rolling(20).std()
    g["bb_width"] = (4.0 * bb_std) / c.rolling(20).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    g["rsi_14"] = 100.0 - (100.0 / (1.0 + gain / loss))
    g["gap_pct"] = g["Open"].astype(np.float32) / c.shift(1) - 1.0
    g["ibs"] = (c - l) / (h - l).replace(0, np.nan)
    g["vol_z20"] = (v - v.rolling(20).mean()) / v.rolling(20).std()
    g["dist_hi20"] = c / h.rolling(20).max() - 1.0
    g["trend_eff14"] = (c - c.shift(14)).abs() / c.diff().abs().rolling(14).sum().replace(0, np.nan)

    fwd_ret = c.shift(-horizon) / c - 1.0
    g["target_dir"] = (fwd_ret > 0.0).astype(np.float32)
    g = g.dropna(subset=["target_dir", "sma50_ratio", "rsi_14", "atr_pct", "vol_z20"])
    if len(g) >= 80:
        out_parts.append(g)

panel = pd.concat(out_parts, ignore_index=True)
panel.to_csv(OUT_CSV, index=False)
print(f"[OK] Built {OUT_CSV} with {len(panel)} rows across {panel['ticker'].nunique()} tickers: {sorted(panel['ticker'].unique())}")
