#!/usr/bin/env python3
"""
Build a Sunday Watchlist PDF from cache/after_hours_20261219_064529PM.pkl
using pure ReportLab (read-only on the pickle; safe to run on weekends).
"""

import os
import glob
import pickle
from datetime import datetime
from typing import Any, Dict, List

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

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
    # Prioritize common trading/ML fields if present
    preferred = [
        "Ticker", "ticker", "price", "close", "last_price", "spot",
        "change_pct", "pct_change", "volume", "rsi", "vwap",
        "ml_prob", "prob", "score", "sentiment", "vader_mean", "signal", "bias",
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


def _make_styled_table(data: List[List[Any]], col_widths: List[float], header_color="#0f172a") -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_color)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8),
        ("ALIGN", (0, 0), (-1, 0), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 7.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return tbl


def main() -> None:
    if not os.path.exists(PICKLE_PATH):
        raise FileNotFoundError(f"Pickle not found: {PICKLE_PATH}")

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
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=4,
    )
    sub_style = ParagraphStyle(
        "SubStyle",
        parent=styles["Normal"],
        fontSize=8.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=10,
    )
    h2_style = ParagraphStyle(
        "H2Style",
        parent=styles["Heading2"],
        fontSize=11.5,
        textColor=colors.HexColor("#1e40af"),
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

    # --- Section 1: Summary KPI Table ---
    vader_rows_count = len(vader_df) if isinstance(vader_df, pd.DataFrame) else 0
    kpi_data = [
        ["Scan Tickers", "Tickers w/ Stats", "VADER Articles", "Source Pickle Status", "Generated At"],
        [
            str(len(scan_tickers)),
            str(len(stats_by_ticker) if hasattr(stats_by_ticker, "__len__") else 0),
            str(vader_rows_count),
            "Read-Only (Unmodified)",
            datetime.now().strftime("%Y-%m-%d %I:%M:%S %p"),
        ],
    ]
    story.append(_make_styled_table(kpi_data, [1.5 * inch, 1.5 * inch, 1.5 * inch, 2.5 * inch, 3.2 * inch], "#1e293b"))
    story.append(Spacer(1, 10))

    # --- Section 2: Ticker Watchlist Table ---
    story.append(Paragraph("1. Saved Ticker Watchlist (from stats_by_ticker / scan_tickers)", h2_style))
    rows = _extract_ticker_rows(stats_by_ticker, scan_tickers)
    if rows:
        cols = _pick_columns(rows, max_cols=9)
        usable_w = 10.2 * inch
        col_w = [usable_w / len(cols)] * len(cols)
        table_data = [cols]
        for r in rows[:60]:
            table_data.append([Paragraph(_fmt_val(r.get(c)), cell_style) for c in cols])
        story.append(_make_styled_table(table_data, col_w, "#0f172a"))
    else:
        story.append(Paragraph("No ticker rows found in stats_by_ticker or scan_tickers.", sub_style))

    story.append(Spacer(1, 10))

    # --- Section 3: Top Bullish & Bearish VADER Sentiment ---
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
            b_data = [show_cols] + [
                [Paragraph(_fmt_val(row.get(c)), cell_style) for c in show_cols]
                for _, row in bull_df.iterrows()
            ]
            story.append(_make_styled_table(b_data, v_widths, "#065f46"))
            story.append(Spacer(1, 8))

            story.append(Paragraph("<b>Top 15 Bearish Headlines</b>", sub_style))
            br_data = [show_cols] + [
                [Paragraph(_fmt_val(row.get(c)), cell_style) for c in show_cols]
                for _, row in bear_df.iterrows()
            ]
            story.append(_make_styled_table(br_data, v_widths, "#991b1b"))
        else:
            sample_df = vader_df.head(20)
            s_data = [show_cols] + [
                [Paragraph(_fmt_val(row.get(c)), cell_style) for c in show_cols]
                for _, row in sample_df.iterrows()
            ]
            story.append(_make_styled_table(s_data, v_widths, "#1e40af"))
    else:
        story.append(Paragraph("vader_df is empty or not a DataFrame.", sub_style))

    # --- Section 4: Feed Diagnostics ---
    if isinstance(feed_diag, dict) and feed_diag:
        story.append(Spacer(1, 10))
        story.append(Paragraph("3. Feed Diagnostics Snapshot", h2_style))
        fd_data = [["Key", "Value"]]
        for k, v in list(feed_diag.items())[:20]:
            fd_data.append([Paragraph(_fmt_val(k), cell_style), Paragraph(_fmt_val(v), cell_style)])
        story.append(_make_styled_table(fd_data, [2.5 * inch, 7.7 * inch], "#334155"))

    doc.build(story)
    print(f"Sunday Watchlist PDF generated: {OUT_PDF}")


if __name__ == "__main__":
    main()
