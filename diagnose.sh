#!/usr/bin/env bash
set -u
echo "================================================="
echo "  options-ml-lab 8-Point Health Check"
echo "================================================="

echo "[1/8] Working dir & Python venv:"
pwd
/home/vthom/options-ml-lab/.venv/bin/python -c "import sys; print('  Python:', sys.executable)"

echo "[2/8] Stuck OPTIONS_SESSION_TAG check:"
env | grep OPTIONS_SESSION_TAG || echo "  OK - Not set in env (wall-clock mode active)"

echo "[3/8] Syntax check (all 6 core Python files):"
/home/vthom/options-ml-lab/.venv/bin/python -m py_compile \
  MainCodev4_v5_final_5min_ready_upgraded_final.py \
  fastlivev4upgradev5_5min_ready_upgraded_final.py \
  run_watchlist_exact.py execution_gate.py log_trade.py ledger_summary.py \
  && echo "  OK - All 6 files compile cleanly" || echo "  FAIL - Syntax error detected!"

echo "[4/8] Hard Execution Gate check (win_prob_int >= 55 & 0.68 stop):"
grep -nE "win_prob_int >= 55|entry_fill \* 0\.68|ML_SCHEMA_VER" \
  MainCodev4_v5_final_5min_ready_upgraded_final.py \
  fastlivev4upgradev5_5min_ready_upgraded_final.py | head -n 8

echo "[5/8] Ledger schema & summary check:"
/home/vthom/options-ml-lab/.venv/bin/python -c "import pandas as pd; df=pd.read_csv('validation_ledger.csv'); assert {'ticker','result','pnl','closed_date'}.issubset(df.columns); print('  OK - Columns:', list(df.columns), '| rows:', len(df))"
/home/vthom/options-ml-lab/.venv/bin/python ledger_summary.py

echo "[6/8] Cache pickle check:"
ls -lh cache/*.pkl 2>/dev/null || echo "  WARN - No .pkl cache files found (run MainCode to rebuild)"

echo "[7/8] .env presence check (never printed):"
[ -f .env ] && echo "  OK - .env exists locally" || echo "  WARN - .env missing!"

echo "[8/8] Git status summary (short):"
git status -s | head -n 15
echo "================================================="
echo "  DIAGNOSTICS COMPLETE"
echo "================================================="
