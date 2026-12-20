#!/usr/bin/env python3
# --- AUTO-LOAD LOCAL .env (no source .env required) ---
def _load_local_env() -> None:
    import os
    from pathlib import Path
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v

_load_local_env()
# --- END AUTO-LOAD LOCAL .env ---

"""
Permanent, zero-hardcode Watchlist PDF generator.
Dynamically loads the newest session pickle in cache/ and calls
fastlivev4upgradev5_5min_ready_upgraded_final.build_comprehensive_pdf() directly.
"""

import glob
import os
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import fastlivev4upgradev5_5min_ready_upgraded_final as fl


def _get_latest_session_pickle(cache_dir: str = "cache") -> Path:
    candidates = [
        p for p in glob.glob(os.path.join(cache_dir, "*.pkl"))
        if os.path.basename(p) != "ml_walkforward_cache.pkl"
    ]
    if not candidates:
        raise FileNotFoundError(f"No session pickles found in {cache_dir}/")
    return Path(max(candidates, key=os.path.getmtime))


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return default if pd.isna(f) else f
    except (TypeError, ValueError):
        return default


def _build_telemetry(stats_by_ticker: Dict[str, Any], saved: Dict[str, Any]) -> Dict[str, Any]:
    # Prefer ANT if present, otherwise first ticker in the pickle
    lead_sym = saved.get("lead_symbol") or (
        "ANT" if "ANT" in stats_by_ticker else next(iter(stats_by_ticker), "SPY")
    )
    lead_stats = stats_by_ticker.get(lead_sym, {}) if isinstance(stats_by_ticker, dict) else {}
    ext_spot = _safe_float(lead_stats.get("spot") or lead_stats.get("ext_spot"))
    prior_rth_close = _safe_float(lead_stats.get("prior_rth_close") or lead_stats.get("prev_close") or ext_spot)
    ext_gap_pct = ((ext_spot - prior_rth_close) / prior_rth_close * 100.0) if prior_rth_close else 0.0

    pm_low = _safe_float(lead_stats.get("pm_low"))
    pm_high = _safe_float(lead_stats.get("pm_high"))
    ah_low = _safe_float(lead_stats.get("ah_low"))
    ah_high = _safe_float(lead_stats.get("ah_high"))

    return {
        "symbol": lead_sym,
        "ext_spot": ext_spot,
        "prior_rth_close": prior_rth_close,
        "ext_gap_pct": ext_gap_pct,
        "pm_low": pm_low,
        "pm_high": pm_high,
        "pm_range": f"${pm_low:.2f}-${pm_high:.2f}",
        "ah_low": ah_low,
        "ah_high": ah_high,
        "ah_range": f"${ah_low:.2f}-${ah_high:.2f}",
        "bars_count": int(lead_stats.get("bars_count", 0) or 0),
        "csv_5m": str(lead_stats.get("csv_5m", "(weekend watchlist - no 5m CSV)")),
    }

def _build_benchmarks(stats_by_ticker: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    benchmarks: Dict[str, Dict[str, Any]] = {}
    for b_sym in ("SPY", "QQQ"):
        b_stats = stats_by_ticker.get(b_sym, {}) if isinstance(stats_by_ticker, dict) else {}
        spot = _safe_float(b_stats.get("spot"))
        vwap = _safe_float(b_stats.get("vwap"), default=spot)
        benchmarks[b_sym] = {
            "spot": spot,
            "vwap": vwap,
            "orb_low": _safe_float(b_stats.get("orb_low"), default=spot),
            "orb_high": _safe_float(b_stats.get("orb_high"), default=spot),
            "bias": "BULL" if spot >= vwap else "BEAR",
        }
    return benchmarks


def main() -> None:
    pkl_path = _get_latest_session_pickle()
    with open(pkl_path, "rb") as f:
        d = pickle.load(f)

    now_est = datetime.now(fl.EST_TZ)
    rt_mode = fl.detect_runtime_mode(fl.resolve_now_est(now_est))
    ts_str = now_est.strftime("%Y%m%d_%I%M%S%p")
    pdf_out = f"sunday_exact_watchlist_{fl.SCRIPT_VERSION}_{rt_mode['mode_tag']}_{ts_str}.pdf"

    stats_by_ticker = d.get("stats_by_ticker", {}) or {}
    vader_df = d.get("vader_df")
    if not isinstance(vader_df, pd.DataFrame):
        vader_df = pd.DataFrame()
    diagnostics = d.get("feed_diagnostics", {}) or {}
    raw_sent_count = int(d.get("raw_sent_count", len(vader_df)))

    telemetry = _build_telemetry(stats_by_ticker, d)
    benchmarks = _build_benchmarks(stats_by_ticker)

    report_title = (
        f"Sunday Exact Watchlist (All Market Stocks) - Fidelity & Schwab Report ({fl.SCRIPT_VERSION})"
    )
    filter_note = f"DYNAMIC WATCHLIST (Read-Only from {pkl_path.name} | 0 Live Contracts)"

    fl.build_comprehensive_pdf(
        pdf_path=pdf_out,
        report_title=report_title,
        telemetry=telemetry,
        benchmarks=benchmarks,
        rt_mode=rt_mode,
        filter_note=filter_note,
        qty=fl.num_contracts,
        max_contract_cost=fl.budget_cap,
        now_est=now_est,
        cache_file=pkl_path,
        tickets_csv="(weekend watchlist - no live CSV)",
        sent_df=vader_df,
        diagnostics=diagnostics,
        raw_sent_count=raw_sent_count,
        contracts_df=pd.DataFrame(),
        model_summary_map=stats_by_ticker,
    )
    print(f"Exact PDF generated (dynamic, zero hardcoding): {pdf_out}")


if __name__ == "__main__":
    main()