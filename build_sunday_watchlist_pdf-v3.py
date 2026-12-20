#!/usr/bin/env python3
"""
Build a Sunday Watchlist PDF from the latest session pickle in cache/
using pure ReportLab (read-only on the pickle; safe to run on weekends).

v3:
- Dynamically loads the newest session pickle (excludes ml_walkforward_cache.pkl)
- Full unified 7-color legend & ML key across EVERY table & run
- Shows ALL available indicators from stats_by_ticker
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

# Full 7-color palette (same across all runs)
CLR_NAVY = "#0f172a"
CLR_SLATE_DARK = "#1e293b"
CLR_SLATE_HDR = "#334155"
CLR_ZEBRA = "#f8fafc"
CLR_BORDER = "#cbd5e1"

CLR_GREEN_BG, CLR_GREEN_FG, CLR_GREEN_HDR = "#d1fae5", "#065f46", "#065f46"
CLR_TEAL_BG, CLR_TEAL_FG = "#ccfbf1", "#115e59"
CLR_BLUE_BG, CLR_BLUE_FG, CLR_BLUE_HDR = "#dbeafe", "#1e40af", "#1e40af"
CLR_AMBER_BG, CLR_AMBER_FG = "#fef3c7", "#92400e"
CLR_PURPLE_BG, CLR_PURPLE_FG = "#f3e8ff", "#6b21a8"
CLR_RED_BG, CLR_RED_FG, CLR_RED_HDR = "#fee2e2", "#991b1b", "#991b1b"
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
OUT_PDF = f"sunday_watchlist_{datetime.now().strftime('%Y%m%d_%I%M%S%p')}.pdf"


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
    return (s[:72] + "...") if len(s) > 75 else s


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
    c = col_name.strip().lower()
    s = str(raw_val or "").strip().upper()
    num = _to_float(raw_val)

    # SLATE: Untrained (<30d) / Weekend N/A / Neutral
    if s in ("", "-", "NONE", "NAN", "N/A", "WEEKEND", "UNTRAINED") or "UNTRAINED" in s:
        return CLR_SLATE_BG, CLR_SLATE_FG

    # PURPLE: Flow / Gamma / MYVCO
    if any(k in c for k in ("flow", "gamma", "myvco", "gex", "dex")):
        return CLR_PURPLE_BG, CLR_PURPLE_FG
    if any(k in s for k in ("FLOW", "GAMMA", "MYVCO")):
        return CLR_PURPLE_BG, CLR_PURPLE_FG

    # BLUE: Benchmark / Delta (ORB, VWAP, SPY, QQQ)
    if any(k in c for k in ("orb", "vwap", "delta", "benchmark")):
        return CLR_BLUE_BG, CLR_BLUE_FG
    if c in ("ticker", "symbol") and s in ("SPY", "QQQ", "SPX", "IWM", "DIA"):
        return CLR_BLUE_BG, CLR_BLUE_FG

    # TEAL: Sweet Spot / Fair Value (Touch 25%-58%, Limit @ Mid)
    if any(k in c for k in ("touch", "fair_val", "fair value", "limit", "mid", "sweet")):
        if "touch" in c and num is not None:
            pct = num * 100.0 if 0 <= num <= 1.0 else num
            if 25.0 <= pct <= 58.0:
                return CLR_TEAL_BG, CLR_TEAL_FG
        else:
            return CLR_TEAL_BG, CLR_TEAL_FG

    # ML Accuracy / HC / F1
    if any(k in c for k in ("acc", "accuracy")) and num is not None:
        pct = num * 100.0 if 0 <= num <= 1.0 else num
        return (CLR_GREEN_BG, CLR_GREEN_FG) if pct >= 53.0 else ((CLR_AMBER_BG, CLR_AMBER_FG) if pct >= 50.0 else (CLR_RED_BG, CLR_RED_FG))
    if (c in ("hc", "hc_acc", "high_conf") or "hc_" in c) and num is not None:
        pct = num * 100.0 if 0 <= num <= 1.0 else num
        return (CLR_GREEN_BG, CLR_GREEN_FG) if pct >= 57.0 else ((CLR_AMBER_BG, CLR_AMBER_FG) if pct >= 50.0 else (CLR_RED_BG, CLR_RED_FG))
    if "f1" in c and num is not None:
        pct = num * 100.0 if 0 <= num <= 1.0 else num
        return (CLR_GREEN_BG, CLR_GREEN_FG) if pct >= 52.0 else ((CLR_AMBER_BG, CLR_AMBER_FG) if pct >= 50.0 else (CLR_RED_BG, CLR_RED_FG))

    # Bias / Signal / Status
    if any(k in c for k in ("bias", "signal", "direction", "trend", "status", "action")):
        if any(k in s for k in ("BULL", "BUY", "CALL", "GO", "FAVORABLE")):
            return CLR_GREEN_BG, CLR_GREEN_FG
        if any(k in s for k in ("WAIT", "CAUTION", "PENDING")):
            return CLR_AMBER_BG, CLR_AMBER_FG
        if any(k in s for k in ("BEAR", "SELL", "PUT", "SKIP", "DANGER", "STOP", "WIDE")):
            return CLR_RED_BG, CLR_RED_FG
        if any(k in s for k in ("NEUTRAL", "HOLD", "FLAT")):
            return CLR_SLATE_BG, CLR_SLATE_FG

    # VADER sentiment
    if any(k in c for k in ("vader_mean", "compound", "sentiment", "vader_score")) and num is not None:
        if num >= 0.05:
            return CLR_GREEN_BG, CLR_GREEN_FG
        if num <= -0.05:
            return CLR_RED_BG, CLR_RED_FG
        return CLR_SLATE_BG, CLR_SLATE_FG

    # RSI 14
    if "rsi" in c and num is not None:
        if num >= 70.0:
            return CLR_RED_BG, CLR_RED_FG
        if num <= 30.0:
            return CLR_GREEN_BG, CLR_GREEN_FG

    # Yang-Zhang Volatility
    if ("yz_vol" in c or c == "vol") and num is not None:
        if num >= 100.0:
            return CLR_RED_BG, CLR_RED_FG
        if num >= 60.0:
            return CLR_AMBER_BG, CLR_AMBER_FG

    # Earnings / Spread / Feed Diagnostics
    if "earn" in c and s not in ("", "-", "NONE", "NAN", "N/A"):
        return CLR_AMBER_BG, CLR_AMBER_FG
    if "spread" in c and "WIDE" in s:
        return CLR_RED_BG, CLR_RED_FG
    if c == "value":
        if s.startswith("OK"):
            return CLR_GREEN_BG, CLR_GREEN_FG
        if any(k in s for k in ("ERR", "FAIL", "TIMEOUT")):
            return CLR_RED_BG, CLR_RED_FG

    return None


def _extract_ticker_rows(stats_by_ticker: Any, scan_tickers: Any) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if isinstance(stats_by_ticker, dict) and stats_by_ticker:
        for tkr, vals in stats_by_ticker.items():
            if isinstance(vals, dict):
                row = {"Ticker": str(tkr)}
                for k, v in vals.items():
                    if not isinstance(v, (dict, list, pd.DataFrame, pd.Series)):
                        row[str(k)] = v
                rows.append(row)
            else:
                rows.append({"Ticker": str(tkr), "Value": vals})
    elif isinstance(stats_by_ticker, pd.DataFrame) and not stats_by_ticker.empty:
        rows = stats_by_ticker.reset_index().to_dict(orient="records")
    elif isinstance(scan_tickers, (list, tuple, set)) and scan_tickers:
        rows = [{"Ticker": str(t)} for t in scan_tickers]
    return rows


def _pick_all_columns(rows: List[Dict[str, Any]]) -> List[str]:
    if not rows:
        return ["Ticker"]
    seen: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.append(k)
    preferred = [
        "Ticker", "ticker", "spot", "price", "close", "last_price",
        "vader_mean", "vader bias", "vader_bias", "vader_n",
        "yz_vol", "rsi_14", "rsi", "vwap", "orb", "delta",
        "touch", "fair_value", "limit_mid",
        "acc", "ml_acc", "hc", "hc_acc", "f1",
        "flow", "gamma", "myvco",
        "next_earn_dt", "signal", "bias",
    ]
    ordered: List[str] = []
    lower_map = {k.lower(): k for k in seen}
    for p in preferred:
        if p.lower() in lower_map and lower_map[p.lower()] not in ordered:
            ordered.append(lower_map[p.lower()])
    for k in seen:
        if k not in ordered:
            ordered.append(k)
    return ordered


def _make_colored_table(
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
        rendered_row: List[Any] = []
        for c_idx, val in enumerate(raw_row):
            col_name = cols[c_idx]
            txt = _fmt_val(val)
            rule = _color_rule_for_cell(col_name, val) if apply_color_rules else None
            if rule:
                bg_hex, fg_hex = rule
                extra_styles.append(("BACKGROUND", (c_idx, r_idx), (c_idx, r_idx), colors.HexColor(bg_hex)))
                rendered_row.append(Paragraph(f'<font color="{fg_hex}"><b>{txt}</b></font>', cell_style))
            else:
                rendered_row.append(Paragraph(txt, cell_style))
        data.append(rendered_row)

    base_styles = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_color)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 7.2 if len(cols) > 9 else 8.0),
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
    tbl.setStyle(TableStyle(base_styles + extra_styles))
    return tbl


def main() -> None:
    with open(PICKLE_PATH, "rb") as f:
        d = pickle.load(f)

    saved_at = d.get("saved_at_est", "Unknown")
    session_tag = d.get("session_tag", "Unknown")
    sub_window = d.get("sub_window", "Unknown")
    interval_label = d.get("interval_label", "Unknown")
    orb_confirmed = d.get("orb_confirmed", "Unknown")
    raw_sent_count = d.get("raw_sent_count", 0)
    scan_tickers = d.get("scan_tickers", []) or []
    stats_by_ticker = d.get("stats_by_ticker", {})
    vader_df = d.get("vader_df")
    feed_diag = d.get("feed_diagnostics", {})

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleStyle", parent=styles["Heading1"], fontSize=16.5, textColor=colors.HexColor(CLR_NAVY), spaceAfter=4)
    sub_style = ParagraphStyle("SubStyle", parent=styles["Normal"], fontSize=8.0, textColor=colors.HexColor("#475569"), spaceAfter=6)
    h2_style = ParagraphStyle("H2Style", parent=styles["Heading2"], fontSize=11.0, textColor=colors.HexColor(CLR_BLUE_HDR), spaceBefore=10, spaceAfter=4)
    cell_style = ParagraphStyle("CellStyle", parent=styles["Normal"], fontSize=6.4, leading=7.6)

    doc = SimpleDocTemplate(
        OUT_PDF, pagesize=landscape(letter),
        leftMargin=0.35 * inch, rightMargin=0.35 * inch,
        topMargin=0.35 * inch, bottomMargin=0.35 * inch,
    )

    story: List[Any] = []
    story.append(Paragraph("Sunday Options Watchlist & Sentiment Prep (Monday Open)", title_style))
    story.append(Paragraph(
        f"Source Pickle: <b>{PICKLE_PATH}</b> | Saved: <b>{saved_at}</b> | "
        f"Session: <b>{session_tag} / {sub_window}</b> | Interval: <b>{interval_label}</b> | "
        f"ORB Confirmed: <b>{orb_confirmed}</b> | Raw Sentiment Count: <b>{raw_sent_count}</b>",
        sub_style,
    ))

    # Full 7-Color Legend & ML Key
    legend_data = [[
        Paragraph(f'<font color="{CLR_GREEN_FG}"><b>GREEN = Favorable / GO</b><br/>(Acc&ge;53%, HC&ge;57%, F1&ge;52%, Bullish, VADER&ge;0.05, RSI&le;30, OK)</font>', cell_style),
        Paragraph(f'<font color="{CLR_TEAL_FG}"><b>TEAL = Sweet Spot / Fair Value</b><br/>(Touch 25%&ndash;58%, Limit @ Mid)</font>', cell_style),
        Paragraph(f'<font color="{CLR_BLUE_FG}"><b>BLUE = Benchmark / Delta</b><br/>(ORB, VWAP, SPY, QQQ)</font>', cell_style),
        Paragraph(f'<font color="{CLR_AMBER_FG}"><b>AMBER = Caution / Wait</b><br/>(50.0%&ndash;52.9%, Pending Trigger, Vol 60&ndash;99%, Earnings)</font>', cell_style),
        Paragraph(f'<font color="{CLR_PURPLE_FG}"><b>PURPLE = Flow / Gamma / MYVCO</b><br/>(Options Flow, Gamma, MYVCO)</font>', cell_style),
        Paragraph(f'<font color="{CLR_RED_FG}"><b>RED = Skip / Danger / Stop-Loss</b><br/>(&lt;50.0%, Wide Spread, Bearish, RSI&ge;70, Vol&ge;100%, Err)</font>', cell_style),
        Paragraph(f'<font color="{CLR_SLATE_FG}"><b>SLATE = Untrained / N/A</b><br/>(&lt;30d / Weekend N/A / Neutral)</font>', cell_style),
    ]]
    legend_tbl = Table(legend_data, colWidths=[1.47 * inch] * 7)
    legend_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), colors.HexColor(CLR_GREEN_BG)),
        ("BACKGROUND", (1, 0), (1, 0), colors.HexColor(CLR_TEAL_BG)),
        ("BACKGROUND", (2, 0), (2, 0), colors.HexColor(CLR_BLUE_BG)),
        ("BACKGROUND", (3, 0), (3, 0), colors.HexColor(CLR_AMBER_BG)),
        ("BACKGROUND", (4, 0), (4, 0), colors.HexColor(CLR_PURPLE_BG)),
        ("BACKGROUND", (5, 0), (5, 0), colors.HexColor(CLR_RED_BG)),
        ("BACKGROUND", (6, 0), (6, 0), colors.HexColor(CLR_SLATE_BG)),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor(CLR_BORDER)),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(Paragraph("<b>Built-In Color Legend &amp; ML Key:</b>", ParagraphStyle("LegTitle", parent=styles["Normal"], fontSize=7.8, spaceAfter=2)))
    story.append(legend_tbl)
    story.append(Spacer(1, 8))

    # KPI Summary
    vader_rows_count = len(vader_df) if isinstance(vader_df, pd.DataFrame) else 0
    kpi_cols = ["Scan Tickers", "Tickers w/ Stats", "VADER Articles", "Source Pickle Status", "Generated At"]
    kpi_rows = [[str(len(scan_tickers)), str(len(stats_by_ticker) if hasattr(stats_by_ticker, "__len__") else 0), str(vader_rows_count), "Read-Only (Unmodified)", datetime.now().strftime("%Y-%m-%d %I:%M:%S %p")]]
    story.append(_make_colored_table(kpi_cols, kpi_rows, [1.5 * inch, 1.5 * inch, 1.5 * inch, 2.5 * inch, 3.3 * inch], CLR_SLATE_DARK, cell_style, apply_color_rules=False))
    story.append(Spacer(1, 8))

    # All Indicators Watchlist Table
    story.append(Paragraph("1. Saved Ticker Watchlist — All Indicators (from stats_by_ticker / scan_tickers)", h2_style))
    rows = _extract_ticker_rows(stats_by_ticker, scan_tickers)
    if rows:
        cols = _pick_all_columns(rows)
        usable_w = 10.3 * inch
        col_w = [usable_w / len(cols)] * len(cols)
        raw_matrix = [[r.get(c) for c in cols] for r in rows[:60]]
        story.append(_make_colored_table(cols, raw_matrix, col_w, CLR_NAVY, cell_style, apply_color_rules=True))
    else:
        story.append(Paragraph("No ticker rows found in stats_by_ticker or scan_tickers.", sub_style))

    story.append(Spacer(1, 10))

    # VADER News Sentiment Highlights
    story.append(Paragraph("2. VADER News Sentiment Highlights (from vader_df)", h2_style))
    if isinstance(vader_df, pd.DataFrame) and not vader_df.empty:
        score_col = next((c for c in ["compound", "sentiment", "score", "vader_score"] if c in vader_df.columns), None)
        tkr_col = next((c for c in ["ticker", "Ticker", "symbol", "Symbol"] if c in vader_df.columns), None)
        title_col = next((c for c in ["title", "headline", "Title", "Headline", "text"] if c in vader_df.columns), None)

        show_cols = [c for c in [tkr_col, score_col, title_col] if c] or list(vader_df.columns[:4])
        v_widths = [1.0 * inch, 1.0 * inch, 8.3 * inch] if (len(show_cols) == 3 and title_col) else [10.3 * inch / len(show_cols)] * len(show_cols)

        if score_col:
            bull_df = vader_df.sort_values(score_col, ascending=False).head(15)
            bear_df = vader_df.sort_values(score_col, ascending=True).head(15)

            story.append(Paragraph("<b>Top 15 Bullish Headlines</b>", sub_style))
            story.append(_make_colored_table(show_cols, [[r.get(c) for c in show_cols] for _, r in bull_df.iterrows()], v_widths, CLR_GREEN_HDR, cell_style, True))
            story.append(Spacer(1, 8))

            story.append(Paragraph("<b>Top 15 Bearish Headlines</b>", sub_style))
            story.append(_make_colored_table(show_cols, [[r.get(c) for c in show_cols] for _, r in bear_df.iterrows()], v_widths, CLR_RED_HDR, cell_style, True))
        else:
            story.append(_make_colored_table(show_cols, [[r.get(c) for c in show_cols] for _, r in vader_df.head(20).iterrows()], v_widths, CLR_BLUE_HDR, cell_style, True))
    else:
        story.append(Paragraph("vader_df is empty or not a DataFrame.", sub_style))

    # Feed Diagnostics
    if isinstance(feed_diag, dict) and feed_diag:
        story.append(Spacer(1, 10))
        story.append(Paragraph("3. Feed Diagnostics Snapshot", h2_style))
        story.append(_make_colored_table(["Key", "Value"], [[k, v] for k, v in list(feed_diag.items())[:20]], [2.5 * inch, 7.8 * inch], CLR_SLATE_HDR, cell_style, True))

    doc.build(story)
    print(f"Sunday Watchlist PDF generated (v3 full 7-color legend + all indicators): {OUT_PDF}")


if __name__ == "__main__":
    main()