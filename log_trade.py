import csv
import sys
from datetime import datetime
from pathlib import Path

LEDGER = Path("validation_ledger.csv")
FIELDS = ["ticker", "result", "pnl", "closed_date"]

if len(sys.argv) < 4:
    print("Usage: python log_trade.py <TICKER> <WIN|LOSS> <PNL>")
    sys.exit(1)

ticker = sys.argv[1].upper().strip()
raw_res = sys.argv[2].upper().strip()
result = (
    "WIN"
    if raw_res in ("W", "WIN", "WON", "HIT TGT")
    else ("LOSS" if raw_res in ("L", "LOSS", "LOST", "HIT STOP") else raw_res)
)
pnl = round(float(sys.argv[3]), 2)
date_str = datetime.now().strftime("%Y-%m-%d")

write_header = not LEDGER.exists() or LEDGER.stat().st_size == 0
with LEDGER.open("a", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if write_header:
        w.writeheader()
    w.writerow({"ticker": ticker, "result": result, "pnl": pnl, "closed_date": date_str})

rows = list(csv.DictReader(LEDGER.open("r", encoding="utf-8")))
sym_rows = [r for r in rows if r.get("ticker", "").upper() == ticker]
wins = sum(
    1
    for r in sym_rows
    if any(k in r.get("result", "").upper() for k in ("WON", "WIN", "HIT TGT"))
)
n = len(sym_rows)
wr = (wins / n) * 100.0 if n else 0.0
status = "ACTIVE in TICKER_LEDGER_WR" if n >= 5 else f"{5 - n} more needed for min_closed=5"
print(f"Logged {ticker} {result} (${pnl:+.2f}) on {date_str} | Total: {n} ({wr:.1f}% WR) -> {status}")
