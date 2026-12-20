#!/usr/bin/env python3
"""
build_sunday_watchlist_pdf-v4.py
Generates a Sunday Watchlist PDF matching the EXACT 8-section structure,
headings, tables, and 7-color legend rules of:
market_top60_highest_grossing_options_v19_no0dte_v5_after_hours_20261218_062646PM.pdf

Reads dynamically from the newest session pickle in cache/ (read-only;
excludes ml_walkforward_cache.pkl). Safe to run on weekends.
"""

import glob
import os
import pickle
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# ---------------------------------------------------------------------------
# EXACT 7-COLOR UNIFIED PALETTE (Identical across all runs)
# ---------------------------------------------------------------------------
CLR_NAVY = "#0f172a"
CLR_SLATE_DARK = "#1e293b"
CLR_SLATE_HDR = "#334155"
CLR_ZEBRA = "#f8fafc"
CLR_BORDER = "#cbd5e1"

# GREEN = Favorable / GO (Acc>=53%, HC>=57%, F1>=52%)
CLR_GREEN_BG, CLR_GREEN_FG, CLR_GREEN_HDR = "#d1fae5", "#065f46", "#065f46"
# TEAL = Sweet Spot / Fair Value (Touch 25%-58%, Limit @ Mid)
CLR_TEAL_BG, CLR_TEAL_FG = "#ccfbf1", "#115e59"
# BLUE = Benchmark / Delta (ORB, VWAP, SPY, QQQ)
CLR_BLUE_BG, CLR_BLUE_FG, CLR_BLUE_HDR = "#dbeafe", "#1e40af", "#1e40af"
# AMBER = Caution / Wait (50.0%-52.9%, Pending Trigger)
CLR_AMBER_BG, CLR_AMBER_FG = "#fef3c7", "#92400e"
# PURPLE = Flow / Gamma / MYVCO
CLR_PURPLE_BG, CLR_PURPLE_FG = "#f3e8ff", "#6b21a8"
# RED = Skip / Danger / Stop-Loss (<50.0%, Wide Spread)
CLR_RED_BG, CLR_RED_FG, CLR_RED_HDR = "#fee2e2", "#991b1b", "#991b1b"
# SLATE = Untrained (<30d) / Weekend N/A
CLR_SLATE_BG, CLR_SLATE_FG = "#f1f5f9", "#334155"


def _get_latest_session_pickle(cache_dir: str = "cache") -> str:
    candidates = [
        p for p in glob.glob(os.path.join(cache_dir, "*.pkl"))
        if os.path.basename(p) != "ml_walkforward_cache.pkl"
    ]
    if not candidates:
        raise FileNotFoundError(f"No session pickles found in {cache_dir}/")
    return max(candidates, key=os.path.getmtime)


PICKLE_PATH = _get_latest_session_pickle()
OUT_PDF = f"market_top60_sunday_watchlist_v19_no0dte_v5_{datetime.now().strftime('%Y%m%d_%I%M%S%p')}.pdf"


def _fmt_val(v: Any) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, float):
        if pd.isna(v):
            return "N/A"
        return f"{v:.3f}" if abs(v) < 10 else f"{v:,.2f}"
    if isinstance(v, (int, bool)):
        return str(v)
    s = str(v).replace("\n", " ").strip()
    return (s[:85] + "...") if len(s) > 88 else s


def _to_float(v: Any) -> Optional[float]:
    if v is None or isinstance(v, bool):
        return None
    try:
        s = str(v).replace("%", "").replace("$", "").replace(",", "").strip()
        f = float(s)
        return None if pd.isna(f) else f
    except (ValueError, TypeError):
        return None


def _color_rule_for_cell(col_name: str, raw_val: Any) -> Optional[Tuple[str, str]]:
    """
    Unified 7-color legend rules from v19_no0dte_v5:
    - GREEN  = Favorable / GO (Acc>=53%, HC>=57%, F1>=52%)
    - TEAL   = Sweet Spot / Fair Value (Touch 25%-58%, Limit @ Mid)
    - BLUE   = Benchmark / Delta (ORB, VWAP, SPY, QQQ)
    - AMBER  = Caution / Wait (50.0%-52.9%, Pending Trigger)
    - PURPLE = Flow / Gamma / MYVCO
    - RED    = Skip / Danger / Stop-Loss (<50.0%, Wide Spread)
    - SLATE  = Untrained (<30d) / Weekend N/A
    """
    c = col_name.strip().lower()
    s = str(raw_val or "").strip().upper()
    num = _to_float(raw_val)

    # SLATE: Untrained (<30d) / Weekend N/A
    if s in ("", "-", "NONE", "NAN", "N/A", "WEEKEND", "UNTRAINED") or "UNTRAINED" in s or "WKND" in s:
        return CLR_SLATE_BG, CLR_SLATE_FG

    # PURPLE: Flow / Gamma / MYVCO
    if any(k in c for k in ("flow", "gamma", "myvco", "gex", "dex")) or any(k in s for k in ("FLOW", "GAMMA", "MYVCO", "UOA")):
        return CLR_PURPLE_BG, CLR_PURPLE_FG

    # BLUE: Benchmark / Delta (ORB, VWAP, SPY, QQQ)
    if any(k in c for k in ("orb", "vwap", "delta", "benchmark")) or (c in ("ticker", "symbol") and s in ("SPY", "QQQ", "SPX", "IWM", "DIA")):
        return CLR_BLUE_BG, CLR_BLUE_FG

    # TEAL: Sweet Spot / Fair Value (Touch 25%-58%, Limit @ Mid)
    if any(k in c for k in ("touch", "fair_val", "fair value", "limit", "mid", "sweet")):
        if "touch" in c and num is not None:
            pct = num * 100.0 if 0 <= num <= 1.0 else num
            if 25.0 <= pct <= 58.0:
                return CLR_TEAL_BG, CLR_TEAL_FG
        else:
            return CLR_TEAL_BG, CLR_TEAL_FG

    # ML Acc / HC / F1
    if ("acc" in c or "accuracy" in c) and num is not None:
        pct = num * 100.0 if 0 <= num <= 1.0 else num
        if pct >= 53.0:
            return CLR_GREEN_BG, CLR_GREEN_FG
        if pct >= 50.0:
            return CLR_AMBER_BG, CLR_AMBER_FG
        return CLR_RED_BG, CLR_RED_FG
    if (c in ("hc", "hc_acc") or "hc" in c) and num is not None:
        pct = num * 100.0 if 0 <= num <= 1.0 else num
        if pct >= 57.0:
            return CLR_GREEN_BG, CLR_GREEN_FG
        if pct >= 50.0:
            return CLR_AMBER_BG, CLR_AMBER_FG
        return CLR_RED_BG, CLR_RED_FG
    if "f1" in c and num is not None:
        pct = num * 100.0 if 0 <= num <= 1.0 else num
        if pct >= 52.0:
            return CLR_GREEN_BG, CLR_GREEN_FG
        if pct >= 50.0:
            return CLR_AMBER_BG, CLR_AMBER_FG
        return CLR_RED_BG, CLR_RED_FG

    # Status / Bias / Verdict
    if any(k in c for k in ("bias", "status", "signal", "verdict", "action", "active")):
        if any(k in s for k in ("BULL", "GO", "PASS", "CONFIRMED", "STRONGEST", "ACTIVE", "TRIGGERED", "OK")):
            return CLR_GREEN_BG, CLR_GREEN_FG
        if any(k in s for k in ("WAIT", "STANDBY", "CAUTION", "PENDING", "MODERATE", "COIN FLIP")):
            return CLR_AMBER_BG, CLR_AMBER_FG
        if any(k in s for k in ("BEAR", "SKIP", "DANGER", "STOP", "WIDE", "TRAP", "FAIL", "ERR")):
            return CLR_RED_BG, CLR_RED_FG
        if any(k in s for k in ("NEUTRAL", "HOLD", "FLAT")):
            return CLR_SLATE_BG, CLR_SLATE_FG

    # VADER Compound / Mean
    if any(k in c for k in ("vader_mean", "comp", "compound", "sentiment")) and num is not None:
        if num >= 0.05:
            return CLR_GREEN_BG, CLR_GREEN_FG
        if num <= -0.05:
            return CLR_RED_BG, CLR_RED_FG
        return CLR_SLATE_BG, CLR_SLATE_FG

    # RSI / YZ Vol
    if "rsi" in c and num is not None:
        if num >= 70.0:
            return CLR_RED_BG, CLR_RED_FG
        if num <= 30.0:
            return CLR_GREEN_BG, CLR_GREEN_FG
    if ("yz" in c or c == "vol") and num is not None:
        if num >= 100.0:
            return CLR_RED_BG, CLR_RED_FG
        if num >= 60.0:
            return CLR_AMBER_BG, CLR_AMBER_FG

    return None


def _make_table(
    cols: List[str],
    raw_rows: List[List[Any]],
    col_widths: List[float],
    header_color: str,
    cell_style: ParagraphStyle,
    apply_color_rules: bool = True,
) -> Table:
    data: List[List[Any]] = [cols]
    extra_styles: List[Tuple] = []

    for r_idx, raw_row in enumerate(raw_rows, start=1):
        row_cells: List[Any] = []
        for c_idx, val in enumerate(raw_row):
            col_name = cols[c_idx]
            txt = _fmt_val(val)
            rule = _color_rule_for_cell(col_name, val) if apply_color_rules else None
            if rule:
                bg_hex, fg_hex = rule
                extra_styles.append(("BACKGROUND", (c_idx, r_idx), (c_idx, r_idx), colors.HexColor(bg_hex)))
                row_cells.append(Paragraph(f'<font color="{fg_hex}"><b>{txt}</b></font>', cell_style))
            else:
                row_cells.append(Paragraph(txt, cell_style))
        data.append(row_cells)

    base = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_color)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 6.8 if len(cols) > 9 else 7.6),
        ("ALIGN", (0, 0), (-1, 0), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(CLR_ZEBRA)]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor(CLR_BORDER)),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle(base + extra_styles))
    return tbl


def main() -> None:
    with open(PICKLE_PATH, "rb") as f:
        d = pickle.load(f)

    saved_at = d.get("saved_at_est", "Unknown")
    session_tag = d.get("session_tag", "AFTER_HOURS")
    sub_window = d.get("sub_window", "WEEKEND")
    interval_label = d.get("interval_label", "after_hours")
    orb_confirmed = d.get("orb_confirmed", False)
    raw_sent_count = d.get("raw_sent_count", 0)
    scan_tickers = d.get("scan_tickers", []) or []
    stats_by_ticker = d.get("stats_by_ticker", {}) or {}
    vader_df = d.get("vader_df")
    feed_diag = d.get("feed_diagnostics", {}) or {}

    vader_count = len(vader_df) if isinstance(vader_df, pd.DataFrame) else 0
    mean_comp = float(vader_df["compound"].mean()) if (isinstance(vader_df, pd.DataFrame) and "compound" in vader_df.columns and not vader_df.empty) else 0.0
    med_comp = float(vader_df["compound"].median()) if (isinstance(vader_df, pd.DataFrame) and "compound" in vader_df.columns and not vader_df.empty) else 0.0
    agg_bias = "BULLISH" if mean_comp >= 0.05 else ("BEARISH" if mean_comp <= -0.05 else "NEUTRAL")

    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("TitleSt", parent=styles["Heading1"], fontSize=15.0, textColor=colors.HexColor(CLR_NAVY), spaceAfter=3)
    sub_st = ParagraphStyle("SubSt", parent=styles["Normal"], fontSize=7.4, textColor=colors.HexColor("#475569"), spaceAfter=6)
    h2_st = ParagraphStyle("H2St", parent=styles["Heading2"], fontSize=10.2, textColor=colors.HexColor(CLR_BLUE_HDR), spaceBefore=9, spaceAfter=3)
    cell_st = ParagraphStyle("CellSt", parent=styles["Normal"], fontSize=6.1, leading=7.2)

    doc = SimpleDocTemplate(
        OUT_PDF, pagesize=landscape(letter),
        leftMargin=0.35 * inch, rightMargin=0.35 * inch,
        topMargin=0.35 * inch, bottomMargin=0.35 * inch,
    )
    story: List[Any] = []
    W = 10.3 * inch

    # Title Banner
    story.append(Paragraph("Top 60 Highest-Grossing Options Contracts (All Market Stocks) - Fidelity & Schwab Report (v19_no0dte_v5)", title_st))
    story.append(Paragraph(
        f"Version: <b>v19_no0dte_v5</b> | Generated: <b>{datetime.now().strftime('%m/%d/%Y %I:%M %p EST')}</b> | "
        f"Source Pickle: <b>{PICKLE_PATH}</b> (Saved: {saved_at}) | "
        f"Active Mode: <b>{session_tag} / {sub_window}</b> | "
        f"VADER: <b>{agg_bias} ({mean_comp:+.4f})</b> across <b>{vader_count} Unique ({raw_sent_count} Raw)</b>",
        sub_st,
    ))

    # Built-In 7-Color Legend & ML Key (Identical to reference PDF)
    legend_data = [[
        Paragraph(f'<font color="{CLR_GREEN_FG}"><b>GREEN = Favorable / GO</b><br/>(Acc&ge;53%, HC&ge;57%, F1&ge;52%)</font>', cell_st),
        Paragraph(f'<font color="{CLR_TEAL_FG}"><b>TEAL = Sweet Spot / Fair Value</b><br/>(Touch 25%&ndash;58%, Limit @ Mid)</font>', cell_st),
        Paragraph(f'<font color="{CLR_BLUE_FG}"><b>BLUE = Benchmark / Delta</b><br/>(ORB, VWAP, SPY, QQQ)</font>', cell_st),
        Paragraph(f'<font color="{CLR_AMBER_FG}"><b>AMBER = Caution / Wait</b><br/>(50.0%&ndash;52.9%, Pending Trigger)</font>', cell_st),
        Paragraph(f'<font color="{CLR_PURPLE_FG}"><b>PURPLE = Flow / Gamma / MYVCO</b><br/>(Flow, Gamma, MYVCO)</font>', cell_st),
        Paragraph(f'<font color="{CLR_RED_FG}"><b>RED = Skip / Danger / Stop-Loss</b><br/>(&lt;50.0%, Wide Spread)</font>', cell_st),
        Paragraph(f'<font color="{CLR_SLATE_FG}"><b>SLATE = Untrained / N/A</b><br/>(&lt;30d / Weekend N/A)</font>', cell_st),
    ]]
    leg_tbl = Table(legend_data, colWidths=[W / 7.0] * 7)
    leg_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), colors.HexColor(CLR_GREEN_BG)),
        ("BACKGROUND", (1, 0), (1, 0), colors.HexColor(CLR_TEAL_BG)),
        ("BACKGROUND", (2, 0), (2, 0), colors.HexColor(CLR_BLUE_BG)),
        ("BACKGROUND", (3, 0), (3, 0), colors.HexColor(CLR_AMBER_BG)),
        ("BACKGROUND", (4, 0), (4, 0), colors.HexColor(CLR_PURPLE_BG)),
        ("BACKGROUND", (5, 0), (5, 0), colors.HexColor(CLR_RED_BG)),
        ("BACKGROUND", (6, 0), (6, 0), colors.HexColor(CLR_SLATE_BG)),
        ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor(CLR_BORDER)),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(Paragraph("<b>Built-In Color Legend &amp; ML Key:</b>", ParagraphStyle("LegT", parent=styles["Normal"], fontSize=7.4, spaceAfter=2)))
    story.append(leg_tbl)
    story.append(Spacer(1, 6))

    # =========================================================================
    # SECTION 1: Extended-Hours Session Telemetry & Market Benchmarks
    # =========================================================================
    story.append(Paragraph("1. Extended-Hours Session Telemetry & Market Benchmarks (SPY/QQQ VWAP & 15m ORB)", h2_st))
    spy_spot = _fmt_val(stats_by_ticker.get("SPY", {}).get("spot", "N/A")) if isinstance(stats_by_ticker, dict) else "N/A"
    qqq_spot = _fmt_val(stats_by_ticker.get("QQQ", {}).get("spot", "N/A")) if isinstance(stats_by_ticker, dict) else "N/A"
    sec1_cols = ["Active Mode (EST)", "Session / Sub-Window", "Interval", "ORB Confirmed", "SPY Spot", "QQQ Spot", "Scan Pool", "Source Pickle"]
    sec1_rows = [[
        f"{datetime.now().strftime('%m/%d/%Y %I:%M %p EST')}",
        f"{session_tag} / {sub_window}",
        str(interval_label),
        str(orb_confirmed),
        spy_spot,
        qqq_spot,
        f"{len(scan_tickers)} Tickers",
        os.path.basename(PICKLE_PATH),
    ]]
    story.append(_make_table(sec1_cols, sec1_rows, [W * 0.16, W * 0.14, W * 0.09, W * 0.09, W * 0.08, W * 0.08, W * 0.09, W * 0.27], CLR_NAVY, cell_st, True))
    story.append(Spacer(1, 4))

    # =========================================================================
    # SECTION 1B: 7-Model Walk-Forward ML Accuracy / Ticker Watchlist
    # =========================================================================
    story.append(Paragraph("1B. 7-Model Walk-Forward ML Accuracy & Saved Ticker Indicators (All Tickers)", h2_st))
    t_rows = []
    if isinstance(stats_by_ticker, dict) and stats_by_ticker:
        all_keys = []
        for tkr, vals in stats_by_ticker.items():
            if isinstance(vals, dict):
                for k, v in vals.items():
                    if not isinstance(v, (dict, list, pd.DataFrame, pd.Series)) and k not in all_keys:
                        all_keys.append(k)
        ml_cols = ["Ticker"] + all_keys
        for tkr, vals in stats_by_ticker.items():
            if isinstance(vals, dict):
                t_rows.append([tkr] + [vals.get(k, "N/A") for k in all_keys])
        story.append(_make_table(ml_cols, t_rows, [W / len(ml_cols)] * len(ml_cols), CLR_SLATE_DARK, cell_st, True))
    else:
        story.append(Paragraph("Weekend N/A — No per-ticker ML rows in pickle.", sub_st))

    # =========================================================================
    # SECTION 1C: Run-Time Execution Timing Playbook
    # =========================================================================
    story.append(Paragraph("1C. Run-Time Execution Timing Playbook", h2_st))
    p_cols = ["Trading Window (EST)", "Status Now", "How Run-Time Affects Order Entry", "Dynamic Per-Contract 7-Point Rule", "Exit & Stop-Loss Timing (EST)"]
    p_rows = [
        ["Pre-Market (4:00 AM - 9:29 AM EST)", "Standby", "Standard equity options closed (ETF Ext-Hrs 7:30-9:25 AM). Stage Limit Buy-to-Open.", "Mark Pre-Market High/Low; wait for 9:30-9:45 AM 15m ORB.", "Set GTC 50% Stop-Loss immediately after fill."],
        ["Buy at Open (9:30 AM - 10:00 AM EST)", "Standby", "Opening bell widens spreads. Never use Market orders; Limit @ Mid only.", "Higher dynamic RVOL (>=1.5x). Require ALL 7/7 or ORB+VWAP PASS.", "Trail stop tightly if morning momentum stalls by 10:30 AM."],
        ["Intraday Regular (10:01 AM - 3:59 PM EST)", "Standby", "Live options market open. Enter via Limit @ Mid (TIF: Day) on PASS.", "RVOL scales by window (1.3x Morning/Power Hour, 1.1x Midday).", "Close intraday scalps by 3:30-3:45 PM EST."],
        ["After-Hours / Weekend (4:00 PM - 3:59 AM & Wknd)", "ACTIVE", "Standard equity options closed. Do not place Market orders.", "Re-check pre-market gap at 8:00 AM EST; re-run at 9:46 AM EST.", "Queue Profit Target Limit & GTC Stop-Loss next session."],
    ]
    story.append(_make_table(p_cols, p_rows, [W * 0.19, W * 0.08, W * 0.25, W * 0.25, W * 0.23], CLR_NAVY, cell_st, True))

    # =========================================================================
    # SECTION 1D: Automated Dynamic 7-Point Guardrails
    # =========================================================================
    story.append(Paragraph("1D. Quick Reference: Automated Dynamic 7-Point Guardrails (Per Contract)", h2_st))
    g_cols = ["Indicator / Check", "How It Adapts Per Contract", "CALL Pass Condition (GREEN = GO)", "PUT Pass Condition (RED = BEARISH GO)"]
    g_rows = [
        ["15-Min ORB", "High-to-low price box during first 15 minutes after open (9:30-9:45 AM EST).", "Ticker price >= 15m ORB High (bullish breakout).", "Ticker price <= 15m ORB Low (bearish breakdown)."],
        ["Session VWAP", "Volume-Weighted Average Price for the day (institutional fair value).", "Ticker price >= VWAP (buyers control).", "Ticker price <= VWAP (sellers control)."],
        ["SPY & QQQ Auto-Check", "Checks SPY and QQQ live prices vs their own VWAPs automatically.", "SPY >= SPY VWAP AND QQQ >= QQQ VWAP.", "SPY <= SPY VWAP AND QQQ <= QQQ VWAP."],
        ["Dynamic Spread / RVOL / RSI", "Spread cap scales by price tier (<=8% $0.60+, <=15% $0.25-$0.59, <=25% <$0.25).", "Spread PASS, RVOL >= dynamic floor, RSI <= upper bound.", "Spread PASS, RVOL >= dynamic floor, RSI >= lower bound."],
    ]
    story.append(_make_table(g_cols, g_rows, [W * 0.18, W * 0.34, W * 0.24, W * 0.24], CLR_SLATE_HDR, cell_st, True))

    # =========================================================================
    # SECTION 1E: Win Prob & Touch Odds Matrix
    # =========================================================================
    story.append(Paragraph("1E. Quick Reference: How to Use Win Prob & Touch Odds Together", h2_st))
    m_cols = ["Win Prob (ML Stock Direction)", "Touch Odds (Option Delta)", "Verdict", "What It Means & How to Filter in 30 Seconds"]
    m_rows = [
        [">= 60% (HIGH-CONF GO)", "25% - 50%", "Strongest Setup", "ML models back the direction and strike is realistic. Prioritize first in Section 3B."],
        [">= 60% (HIGH-CONF GO)", "< 20%", "Lottery Ticket Trap", "Strike is too far OTM—theta usually eats the contract first. Favor higher Touch Odds."],
        ["< 55% (MODERATE / LOW-CONF)", ">= 30%", "Coin Flip", "Strike is reachable, but ML lacks strong conviction. Treat as secondary / trigger-only."],
        ["< 55%", "< 20%", "Hard Skip", "Weak directional edge + far-OTM strike. Skip unless upgraded live."],
    ]
    story.append(_make_table(m_cols, m_rows, [W * 0.20, W * 0.18, W * 0.16, W * 0.46], CLR_BLUE_HDR, cell_st, True))

    # =========================================================================
    # SECTION 2: All-Media VADER Sentiment Summary, Source Breakdown & Safety-Net
    # =========================================================================
    story.append(Paragraph("2. All-Media VADER Sentiment Summary, Source Breakdown & Safety-Net Staging Guide", h2_st))
    if isinstance(vader_df, pd.DataFrame) and not vader_df.empty and "compound" in vader_df.columns:
        bull_n = int((vader_df["compound"] >= 0.05).sum())
        neu_n = int(((vader_df["compound"] > -0.05) & (vader_df["compound"] < 0.05)).sum())
        bear_n = int((vader_df["compound"] <= -0.05).sum())
        s_cols = ["Aggregate Sentiment", "Articles / Posts", "Mean Comp", "Median Comp", "Bullish", "Neutral", "Bearish"]
        s_rows = [[agg_bias, f"{vader_count} Unique ({raw_sent_count} Raw)", f"{mean_comp:+.4f}", f"{med_comp:+.4f}", f"{bull_n} ({bull_n*100/vader_count:.1f}%)", f"{neu_n} ({neu_n*100/vader_count:.1f}%)", f"{bear_n} ({bear_n*100/vader_count:.1f}%)"]]
        story.append(_make_table(s_cols, s_rows, [W * 0.16, W * 0.20, W * 0.12, W * 0.12, W * 0.13, W * 0.13, W * 0.14], CLR_NAVY, cell_st, True))
        story.append(Spacer(1, 4))

    if isinstance(feed_diag, dict) and feed_diag:
        fd_rows = [[k, v] for k, v in feed_diag.items()]
        story.append(_make_table(["Media Feed / Source", "Diagnostics Status"], fd_rows, [W * 0.30, W * 0.70], CLR_SLATE_HDR, cell_st, True))

    # =========================================================================
    # SECTION 3 / 3B / 4 / 5 / 8: Options Contracts (Live RTH Only -> Weekend N/A)
    # =========================================================================
    for sec_title, note in [
        ("3. Top 60 Highest-Grossing Contracts", "Weekend N/A — Live options chains are closed on Sunday (0 contracts returned). Run Step 5 Monday 9:35 AM+ EST for live contracts."),
        ("3B. Compact Actionable Summary (ML-First Ranked)", "Weekend N/A — Populates automatically when regular market hours open."),
        ("4. Qualifying Fidelity & Schwab Options Order Tickets Table", "Weekend N/A — Populates automatically with OCC symbols, Bid/Ask, Greeks & GTC Stop-Limits during RTH."),
        ("5. Exact Code-Run Console Output - Fidelity & Charles Schwab Step-by-Step Tickets", "Weekend N/A — Step-by-step buy/stop-loss tickets populate during live market runs."),
        ("8. Highest-Probability Contracts Meeting All Triggers, Guardrails, Indicators & Metrics", "Weekend N/A — Final audited HIGH-CONF GO contracts populate during live market runs."),
    ]:
        story.append(Paragraph(sec_title, h2_st))
        story.append(_make_table(["Status", "Weekend / Cache Note"], [["SLATE: Weekend N/A", note]], [W * 0.18, W * 0.82], CLR_SLATE_HDR, cell_st, True))

    # =========================================================================
    # SECTION 6: Complete VADER Scored Media & Article Log (ALL Unique Articles)
    # =========================================================================
    story.append(Paragraph(f"6. Complete VADER Scored Media & Article Log (ALL {vader_count} Unique Articles)", h2_st))
    if isinstance(vader_df, pd.DataFrame) and not vader_df.empty:
        tkr_c = next((c for c in ["ticker", "Ticker", "symbol", "Symbol"] if c in vader_df.columns), None)
        src_c = next((c for c in ["source", "media_source", "Source"] if c in vader_df.columns), None)
        pub_c = next((c for c in ["published_est", "published", "date", "timestamp"] if c in vader_df.columns), None)
        bias_c = next((c for c in ["bias", "Bias", "sentiment_label"] if c in vader_df.columns), None)
        comp_c = next((c for c in ["compound", "comp", "score"] if c in vader_df.columns), None)
        head_c = next((c for c in ["headline", "title", "Headline", "Title", "text"] if c in vader_df.columns), None)

        v_cols = ["#", "Ticker", "Media Source", "Published (EST)", "Bias", "Comp", "Headline"]
        v_widths = [W * 0.04, W * 0.07, W * 0.16, W * 0.13, W * 0.08, W * 0.07, W * 0.45]
        v_rows = []
        for idx, (_, r) in enumerate(vader_df.iterrows(), start=1):
            comp_v = r.get(comp_c, 0.0) if comp_c else 0.0
            bias_v = r.get(bias_c) if bias_c else ("BULLISH" if (_to_float(comp_v) or 0) >= 0.05 else ("BEARISH" if (_to_float(comp_v) or 0) <= -0.05 else "NEUTRAL"))
            v_rows.append([
                idx,
                r.get(tkr_c, "N/A") if tkr_c else "N/A",
                r.get(src_c, "N/A") if src_c else "N/A",
                r.get(pub_c, "N/A") if pub_c else "N/A",
                bias_v,
                comp_v,
                r.get(head_c, "N/A") if head_c else "N/A",
            ])
        story.append(_make_table(v_cols, v_rows, v_widths, CLR_NAVY, cell_st, True))
    else:
        story.append(Paragraph("No VADER articles found in vader_df.", sub_st))

    doc.build(story)
    print(f"Identical 8-section PDF generated: {OUT_PDF} (Source: {PICKLE_PATH})")


if __name__ == "__main__":
    main()
