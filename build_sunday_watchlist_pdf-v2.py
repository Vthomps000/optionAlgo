#!/usr/bin/env python3
"""
Build a Sunday Watchlist PDF from the latest session pickle in cache/
using pure ReportLab (read-only on the pickle; safe to run on weekends).

v2 Updates:
- Dynamically loads the newest session pickle (excludes ml_walkforward_cache.pkl)
- Standardized semantic color rules across the entire PDF for all runs:
  * BULLISH / positive sentiment / OK feeds -> Emerald Green (#065f46 / #d1fae5)
  * BEARISH / negative sentiment / FAIL feeds -> Crimson Red (#991b1b / #fee2e2)
  * NEUTRAL / mixed / caution -> Slate/Amber (#92400e / #fef3c7 or #475569 / #f1f5f9)
  * RSI_14: >= 70 (Overbought = Red), <= 30 (Oversold = Green), else neutral
  * YZ_VOL: >= 100 (Extreme = Red), >= 60 (Elevated = Amber), else neutral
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
# STANDARDIZED COLOR PALETTE (Consistent across all runs)
# ---------------------------------------------------------------------------
CLR_NAVY = "#0f172a"
CLR_SLATE_DARK = "#1e293b"
CLR_BLUE_HEADER = "#1e40af"
CLR_SLATE_HDR = "#334155"
CLR_ZEBRA = "#f8fafc"
CLR_BORDER = "#cbd5e1"

# Semantic status colors (Background, Text)
CLR_GREEN_BG = "#d1fae5"
CLR_GREEN_FG = "#065f46"
CLR_GREEN_HDR = "#065f46"

CLR_RED_BG = "#fee2e2"
CLR_RED_FG = "#991b1b"
CLR_RED_HDR = "#991b1b"

CLR_AMBER_BG = "#fef3c7"
CLR_AMBER_FG = "#92400e"

CLR_NEUTRAL_BG = "#f1f5f9"
CLR_NEUTRAL_FG = "#334155"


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
        return "-"
    if isinstance(v, float):
        if pd.isna(v):
            return "-"
        return f"{v:.3f}" if abs(v) < 10 else f"{v:,.2f}"
    if isinstance(v, (int, bool)):
        return str(v)
    s = str(v).replace("\n", " ").strip()
    return (s[:72] + "...") if len(s) > 75 else s


def _to_float(v: Any) -> Optional[float]:
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
        return None if pd.isna(f) else f
    except (ValueError, TypeError):
        return None


def _color_rule_for_cell(col_name: str, raw_val: Any) -> Optional[Tuple[str, str]]:
    """Return (bg_hex, fg_hex) based on unified color rules for every column."""
    c = col_name.strip().lower()
    s = str(raw_val or "").strip().upper()
    num = _to_float(raw_val)

    # Bias / Signal labels
    if any(k in c for k in ("bias", "signal", "direction", "trend")):
        if "BULL" in s or "BUY" in s or "CALL" in s:
            return CLR_GREEN_BG, CLR_GREEN_FG
        if "BEAR" in s or "SELL" in s or "PUT" in s:
            return CLR_RED_BG, CLR_RED_FG
        if "NEUTRAL" in s or "HOLD" in s or "FLAT" in s:
            return CLR_NEUTRAL_BG, CLR_NEUTRAL_FG

    # VADER sentiment numeric scores (vader_mean / compound / score)
    if any(k in c for k in ("vader_mean", "compound", "sentiment", "vader_score")):
        if num is not None:
            if num >= 0.05:
                return CLR_GREEN_BG, CLR_GREEN_FG
            if num <= -0.05:
                return CLR_RED_BG, CLR_RED_FG
            return CLR_NEUTRAL_BG, CLR_NEUTRAL_FG

    # RSI 14
    if "rsi" in c and num is not None:
        if num >= 70.0:
            return CLR_RED_BG, CLR_RED_FG      # Overbought
        if num <= 30.0:
            return CLR_GREEN_BG, CLR_GREEN_FG  # Oversold

    # Yang-Zhang Volatility (yz_vol)
    if "yz_vol" in c or "vol" == c:
        if num is not None:
            if num >= 100.0:
                return CLR_RED_BG, CLR_RED_FG
            if num >= 60.0:
                return CLR_AMBER_BG, CLR_AMBER_FG

    # Upcoming Earnings Date warning
    if "earn" in c and s and s != "-" and s != "NONE" and s != "NAN":
        return CLR_AMBER_BG, CLR_AMBER_FG

    # Feed Diagnostics status
    if c == "value":
        if s.startswith("OK"):
            return CLR_GREEN_BG, CLR_GREEN_FG
        if "ERR" in s or "FAIL" in s or "TIMEOUT" in s:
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


def _pick_columns(rows: List[Dict[str, Any]], max_cols: int = 9) -> List[str]:
    if not rows:
        return ["Ticker"]
    all_keys = list(rows[0].keys())
    preferred = [
        "Ticker", "ticker", "spot", "price", "close", "last_price",
        "vader_mean", "yz_vol", "vader_bias", "vader bias", "vader_n",
        "rsi_14", "rsi", "next_earn_dt", "vwap", "ml_prob", "signal", "bias",
    ]
    chosen: List[str] = []
    lower_map = {k.lower(): k for k in all_keys}
    for p in preferred:
        if p.lower() in lower_map and lower_map[p.lower()] not in chosen:
            chosen.append(lower_map[p.lower()])
    for k in all_keys:
        if k not in chosen:
            chosen.append(k)
        if len(chosen) >= max_cols:
            break
    return chosen[:max_cols]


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
                styled_p = Paragraph(f'<font color="{fg_hex}"><b>{txt}</b></font>', cell_style)
            else:
                styled_p = Paragraph(txt, cell_style)
            rendered_row.append(styled_p)
        data.append(rendered_row)

    base_styles = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_color)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8),
        ("ALIGN", (0, 0), (-1, 0), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(CLR_ZEBRA)]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor(CLR_BORDER)),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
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
    title_style = ParagraphStyle(
        "TitleStyle",
        parent=styles["Heading1"],
        fontSize=17,
        textColor=colors.HexColor(CLR_NAVY),
        spaceAfter=4,
    )
    sub_style = ParagraphStyle(
        "SubStyle",
        parent=styles["Normal"],
        fontSize=8.3,
        textColor=colors.HexColor("#475569"),
        spaceAfter=8,
    )
    h2_style = ParagraphStyle(
        "H2Style",
        parent=styles["Heading2"],
        fontSize=11.5,
        textColor=colors.HexColor(CLR_BLUE_HEADER),
        spaceBefore=10,
        spaceAfter=5,
    )
    cell_style = ParagraphStyle(
        "CellStyle",
        parent=styles["Normal"],
        fontSize=6.8,
        leading=8.2,
    )

    doc = SimpleDocTemplate(
        OUT_PDF,
        pagesize=landscape(letter),
        leftMargin=0.4 * inch,
        rightMargin=0.4 * inch,
        topMargin=0.4 * inch,
        bottomMargin=0.4 * inch,
    )

    story: List[Any] = []
    story.append(Paragraph("Sunday Options Watchlist & Sentiment Prep (Monday Open)", title_style))
    story.append(Paragraph(
        f"Source Pickle: <b>{PICKLE_PATH}</b> | Saved: <b>{saved_at}</b> | "
        f"Session: <b>{session_tag} / {sub_window}</b> | Interval: <b>{interval_label}</b> | "
        f"ORB Confirmed: <b>{orb_confirmed}</b> | Raw Sentiment Count: <b>{raw_sent_count}</b>",
        sub_style,
    ))

    # --- Legend for Color Rules ---
    legend_text = (
        f'<font color="{CLR_GREEN_FG}"><b>GREEN:</b></font> Bullish / Positive VADER (&ge; 0.05) / RSI Oversold (&le; 30) / Feed OK &nbsp;&nbsp;|&nbsp;&nbsp; '
        f'<font color="{CLR_RED_FG}"><b>RED:</b></font> Bearish / Negative VADER (&le; -0.05) / RSI Overbought (&ge; 70) / YZ Vol &ge; 100% / Feed Error &nbsp;&nbsp;|&nbsp;&nbsp; '
        f'<font color="{CLR_AMBER_FG}"><b>AMBER:</b></font> Elevated YZ Vol (60–99%) / Upcoming Earnings Date &nbsp;&nbsp;|&nbsp;&nbsp; '
        f'<font color="{CLR_NEUTRAL_FG}"><b>SLATE:</b></font> Neutral (-0.05 to +0.05)'
    )
    story.append(Paragraph(legend_text, ParagraphStyle("Legend", parent=styles["Normal"], fontSize=7.2, spaceAfter=8)))

    # --- Section 1: Summary KPI Table ---
    vader_rows_count = len(vader_df) if isinstance(vader_df, pd.DataFrame) else 0
    kpi_cols = ["Scan Tickers", "Tickers w/ Stats", "VADER Articles", "Source Pickle Status", "Generated At"]
    kpi_rows = [[
        str(len(scan_tickers)),
        str(len(stats_by_ticker) if hasattr(stats_by_ticker, "__len__") else 0),
        str(vader_rows_count),
        "Read-Only (Unmodified)",
        datetime.now().strftime("%Y-%m-%d %I:%M:%S %p"),
    ]]
    story.append(_make_colored_table(
        kpi_cols, kpi_rows,
        [1.5 * inch, 1.5 * inch, 1.5 * inch, 2.5 * inch, 3.2 * inch],
        CLR_SLATE_DARK, cell_style, apply_color_rules=False,
    ))
    story.append(Spacer(1, 10))

    # --- Section 2: Ticker Watchlist Table (Color-Coded) ---
    story.append(Paragraph("1. Saved Ticker Watchlist (from stats_by_ticker / scan_tickers)", h2_style))
    rows = _extract_ticker_rows(stats_by_ticker, scan_tickers)
    if rows:
        cols = _pick_columns(rows, max_cols=9)
        usable_w = 10.2 * inch
        col_w = [usable_w / len(cols)] * len(cols)
        raw_matrix = [[r.get(c) for c in cols] for r in rows[:60]]
        story.append(_make_colored_table(cols, raw_matrix, col_w, CLR_NAVY, cell_style, apply_color_rules=True))
    else:
        story.append(Paragraph("No ticker rows found in stats_by_ticker or scan_tickers.", sub_style))

    story.append(Spacer(1, 10))

    # --- Section 3: Top Bullish & Bearish VADER Sentiment (Color-Coded) ---
    story.append(Paragraph("2. VADER News Sentiment Highlights (from vader_df)", h2_style))
    if isinstance(vader_df, pd.DataFrame) and not vader_df.empty:
        score_col = next((c for c in ["compound", "sentiment", "score", "vader_score"] if c in vader_df.columns), None)
        tkr_col = next((c for c in ["ticker", "Ticker", "symbol", "Symbol"] if c in vader_df.columns), None)
        title_col = next((c for c in ["title", "headline", "Title", "Headline", "text"] if c in vader_df.columns), None)

        show_cols = [c for c in [tkr_col, score_col, title_col] if c]
        if not show_cols:
            show_cols = list(vader_df.columns[:4])

        usable_w = 10.2 * inch
        if len(show_cols) == 3 and title_col:
            v_widths = [1.0 * inch, 1.0 * inch, 8.2 * inch]
        else:
            v_widths = [usable_w / len(show_cols)] * len(show_cols)

        if score_col:
            bull_df = vader_df.sort_values(score_col, ascending=False).head(15)
            bear_df = vader_df.sort_values(score_col, ascending=True).head(15)

            story.append(Paragraph("<b>Top 15 Bullish Headlines</b>", sub_style))
            b_rows = [[row.get(c) for c in show_cols] for _, row in bull_df.iterrows()]
            story.append(_make_colored_table(show_cols, b_rows, v_widths, CLR_GREEN_HDR, cell_style, apply_color_rules=True))
            story.append(Spacer(1, 8))

            story.append(Paragraph("<b>Top 15 Bearish Headlines</b>", sub_style))
            br_rows = [[row.get(c) for c in show_cols] for _, row in bear_df.iterrows()]
            story.append(_make_colored_table(show_cols, br_rows, v_widths, CLR_RED_HDR, cell_style, apply_color_rules=True))
        else:
            sample_df = vader_df.head(20)
            s_rows = [[row.get(c) for c in show_cols] for _, row in sample_df.iterrows()]
            story.append(_make_colored_table(show_cols, s_rows, v_widths, CLR_BLUE_HEADER, cell_style, apply_color_rules=True))
    else:
        story.append(Paragraph("vader_df is empty or not a DataFrame.", sub_style))

    # --- Section 4: Feed Diagnostics (Color-Coded) ---
    if isinstance(feed_diag, dict) and feed_diag:
        story.append(Spacer(1, 10))
        story.append(Paragraph("3. Feed Diagnostics Snapshot", h2_style))
        fd_rows = [[k, v] for k, v in list(feed_diag.items())[:20]]
        story.append(_make_colored_table(
            ["Key", "Value"], fd_rows,
            [2.5 * inch, 7.7 * inch],
            CLR_SLATE_HDR, cell_style, apply_color_rules=True,
        ))

    doc.build(story)
    print(f"Sunday Watchlist PDF generated (with unified color rules): {OUT_PDF}")


if __name__ == "__main__":
    main()
