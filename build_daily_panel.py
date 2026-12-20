import gc
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from alpaca.data.enums import Adjustment
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

TICKERS = ["AAPL", "AMD", "NVDA", "TSLA", "INTC", "SPY", "QQQ"]
VIX_PROXY = "VIXY"
START = datetime(2019, 1, 1, tzinfo=timezone.utc)
END = datetime.now(timezone.utc)
HORIZON = 5
OUT_CSV = Path("data/daily_panel.csv")
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

api_key = os.getenv("APCA_API_KEY_ID") or os.getenv("ALPACA_API_KEY")
api_secret = os.getenv("APCA_API_SECRET_KEY") or os.getenv("ALPACA_SECRET_KEY")
if not api_key or not api_secret:
    raise SystemExit("Set ALPACA_API_KEY and ALPACA_SECRET_KEY in your environment first.")

client = StockHistoricalDataClient(api_key, api_secret)

def dl_daily(sym: str) -> pd.DataFrame:
    req = StockBarsRequest(
        symbol_or_symbols=sym,
        timeframe=TimeFrame.Day,
        start=START,
        end=END,
        adjustment=Adjustment.ALL,
    )
    bars = client.get_stock_bars(req).df
    if bars is None or bars.empty:
        return pd.DataFrame()
    if isinstance(bars.index, pd.MultiIndex):
        bars = bars.xs(sym, level="symbol")
    df = bars.reset_index().rename(
        columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df[["timestamp", "Open", "High", "Low", "Close", "Volume"]].sort_values("timestamp")

spy = dl_daily("SPY")
qqq = dl_daily("QQQ")
vix = dl_daily(VIX_PROXY)

spy["spy_ret5"] = spy["Close"].pct_change(5)
spy["spy_regime20"] = spy["Close"] / spy["Close"].rolling(20).mean() - 1.0
qqq["qqq_ret5"] = qqq["Close"].pct_change(5)
vix["vix_lvl"] = vix["Close"]
vix["vix_chg5"] = vix["Close"].pct_change(5)

macro = (
    spy[["timestamp", "spy_ret5", "spy_regime20"]]
    .merge(qqq[["timestamp", "qqq_ret5"]], on="timestamp", how="left")
    .merge(vix[["timestamp", "vix_lvl", "vix_chg5"]], on="timestamp", how="left")
    .sort_values("timestamp")
    .ffill()
)

parts = []
for tkr in TICKERS:
    g = dl_daily(tkr)
    if g.empty or len(g) < 120:
        print(f"[SKIP] {tkr}: insufficient rows")
        continue
    g = g.merge(macro, on="timestamp", how="left").ffill()
    g["ticker"] = tkr

    c = g["Close"].astype(np.float32)
    o = g["Open"].astype(np.float32)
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
    g["bb_width"] = (4.0 * c.rolling(20).std()) / c.rolling(20).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    g["rsi_14"] = 100.0 - (100.0 / (1.0 + gain / loss))
    g["gap_pct"] = o / c.shift(1) - 1.0
    g["ibs"] = (c - l) / (h - l).replace(0, np.nan)
    g["vol_z20"] = (v - v.rolling(20).mean()) / v.rolling(20).std()
    g["dist_hi20"] = c / h.rolling(20).max() - 1.0
    g["trend_eff14"] = (c - c.shift(14)).abs() / c.diff().abs().rolling(14).sum().replace(0, np.nan)
    g["rs_spy_5d"] = g["ret5"] - g["spy_ret5"]
    g["rs_qqq_5d"] = g["ret5"] - g["qqq_ret5"]

    fwd_ret = c.shift(-HORIZON) / c - 1.0
    g["target_dir"] = (fwd_ret > 0.0).astype(np.float32)

    g = g.drop(columns=["spy_ret5", "qqq_ret5"]).dropna()
    parts.append(g)
    print(f"[OK] {tkr}: {len(g)} rows")
    del g; gc.collect()

panel = pd.concat(parts, ignore_index=True).sort_values(["timestamp", "ticker"])
for col in panel.select_dtypes(include=["float64"]).columns:
    panel[col] = panel[col].astype(np.float32)
panel.to_csv(OUT_CSV, index=False)
print(f"[DONE] Saved {OUT_CSV} ({len(panel)} rows, {panel['ticker'].nunique()} tickers)")
