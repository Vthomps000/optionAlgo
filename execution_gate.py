cd /home/vthom/options-ml-lab
cat << 'EOF' > execution_gate.py
import glob
import re
import sys
import pandas as pd

MIN_WIN_PROB = 55.0   # Strict win-prob floor (%)
STOP_MULT = 0.68      # -32% stop-loss (stop_px = entry * 0.68)

pattern = sys.argv[1] if len(sys.argv) > 1 else "fast_live_fidelity_tickets_*.csv"
files = sorted(glob.glob(pattern))
if not files:
    print(f"No CSV found matching: {pattern}")
    sys.exit(1)

latest = files[-1]
df = pd.read_csv(latest)
print(f"=== EXECUTION GATE AUDIT: {latest} ({len(df)} total rows) ===")

def row_text(row) -> str:
    return " | ".join(str(v) for v in row.values if pd.notna(v)).upper()

def extract_win_prob(text: str):
    m = re.search(r"WIN\s*PROB[:\s]*([0-9]+(?:\.[0-9]+)?)\s*%", text)
    if m:
        return float(m.group(1))
    return None

def extract_alignment(text: str):
    m = re.search(r"([0-7])\s*/\s*7", text)
    if m:
        return int(m.group(1))
    return None

actionable = []
watch_only = []

for idx, row in df.iterrows():
    txt = row_text(row)
    reasons = []

    # 1. Require HC-OK and exclude ML-SHRINK / conf_rank = -1
    if "ML-SHRINK" in txt or "CONF_RANK=-1" in txt:
        reasons.append("ML-SHRINK demoted")
    if "HC-OK" not in txt:
        reasons.append("Missing HC-OK")

    # 2. Require Win Prob >= 55% OR (>= 6/7 alignment + TIGHT SPREAD)
    wp = None
    for col in df.columns:
        if any(k in col.lower() for k in ("win_prob", "winprob", "ml_prob")):
            try:
                val = float(str(row[col]).replace("%", "").strip())
                wp = val * 100.0 if 0 < val <= 1.0 else val
                break
            except Exception:
                pass
    if wp is None:
        wp = extract_win_prob(txt)

    align = extract_alignment(txt)
    tight_spread = "TIGHT SPREAD" in txt or "TIGHT" in txt

    has_prob_edge = (wp is not None and wp >= MIN_WIN_PROB)
    has_align_edge = (align is not None and align >= 6 and tight_spread)

    if not (has_prob_edge or has_align_edge):
        reasons.append(f"Low edge (win_prob={wp}, align={align}/7, tight={tight_spread})")

    # 3. Compute -32% stop-loss (stop_px = entry * 0.68)
    limit_px = None
    for col in df.columns:
        if any(k in col.lower() for k in ("limit", "entry", "mid", "ask")):
            try:
                limit_px = float(str(row[col]).replace("$", "").strip())
                if limit_px > 0:
                    break
            except Exception:
                pass
    stop_px = round(limit_px * STOP_MULT, 2) if limit_px else None

    rec = {
        "row": idx + 1,
        "ticker": row.get("ticker", row.get("symbol", row.get("Ticker", "N/A"))),
        "contract": row.get("contract", row.get("option_symbol", row.get("Contract", "N/A"))),
        "win_prob": f"{wp:.1f}%" if wp is not None else "N/A",
        "align": f"{align}/7" if align is not None else "N/A",
        "entry": f"${limit_px:.2f}" if limit_px else "N/A",
        "stop_-32%": f"${stop_px:.2f}" if stop_px else "N/A",
        "gate_reason": "PASS" if not reasons else "; ".join(reasons),
    }

    if not reasons:
        actionable.append(rec)
    else:
        watch_only.append(rec)

print(f"\n[ACTIONABLE - STAGE AT 9:30 AM / CONFIRM 9:45 AM ORB]: {len(actionable)}")
if actionable:
    print(pd.DataFrame(actionable).to_string(index=False))
else:
    print("  NONE PASSED -> DO NOT AUTO-BUY. Stand aside until next live RTH scan.")

print(f"\n[WATCH-ONLY / BLOCKED]: {len(watch_only)}")
if watch_only:
    print(pd.DataFrame(watch_only).head(10).to_string(index=False))
EOF