#!/usr/bin/env python3
"""Build the paper-trading shortlist from a completed scan.

Reads asx_momentum_data.json and daily_bars.json.gz (or .json). Writes
paper_shortlist.json and can render a markdown digest section.

This is selection for paper trading only. It is not a buy signal.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from market_cap import market_caps_unavailable
from paper_config import (
    MARKET_CAP_UNAVAILABLE_KNOWN_RATIO,
    MIN_MARKET_CAP_AUD,
    MIN_MEDIAN_DOLLAR_VOLUME_AUD,
    MIN_PRICE_AUD,
    SHORTLIST_MAX,
    SHORTLIST_MAX_PER_SECTOR,
)
from paper_rules import (
    avg_dollar_volume,
    classify_security,
    count_reasons,
    eligibility_reason,
    latest_session_date,
    median_dollar_volume,
    near_252_high,
    new_high_signal,
    pullback_signal,
    rank_shortlist,
    sector_bucket,
    weekly_failed_breakdowns,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("paper_shortlist")

PAPER_BANNER = (
    "PAPER-TRADING SHORTLIST ONLY. This is not a buy signal. "
    "Chart read, news and earnings checks are still manual."
)


def _load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def load_daily_bars(output_dir: str | Path) -> dict | None:
    output_dir = Path(output_dir)
    gz_path = output_dir / "daily_bars.json.gz"
    json_path = output_dir / "daily_bars.json"
    if gz_path.exists():
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            return json.load(f)
    if json_path.exists():
        return _load_json(json_path)
    return None


def bars_frame(bars: dict, ticker: str) -> pd.DataFrame | None:
    payload = (bars.get("tickers") or {}).get(ticker)
    dates = bars.get("dates") or []
    if not payload or not dates:
        return None
    frame = pd.DataFrame(payload, index=pd.to_datetime(dates))
    rename = {"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}
    frame = frame.rename(columns=rename)
    for col in ("open", "high", "low", "close", "volume"):
        if col not in frame.columns:
            frame[col] = pd.NA
    frame = frame.dropna(subset=["close"])
    if frame.empty:
        return None
    return frame.sort_index()


def _track1_codes(scan: dict) -> set[str]:
    try:
        from momentum_digest import filter_momentum
    except ImportError:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from momentum_digest import filter_momentum
    return {s["t"] for s in filter_momentum(scan.get("stocks") or [])}


def _earnings_date(ticker: str) -> str:
    """Return a reliable next earnings date, or 'not available'. Never guesses."""
    try:
        import yfinance as yf
        cal = yf.Ticker(f"{ticker}.AX").calendar or {}
    except Exception:
        return "not available"
    dates = cal.get("Earnings Date") or []
    estimated = cal.get("Is Earnings Date Estimate")
    if estimated is True:
        return "not available"
    if not dates:
        return "not available"
    first = dates[0]
    try:
        return pd.Timestamp(first).date().isoformat()
    except Exception:
        return "not available"


def build_paper_shortlist(
    scan: dict,
    bars: dict | None,
    *,
    fetch_earnings: bool = False,
) -> dict:
    stocks = {s["t"]: s for s in scan.get("stocks") or []}
    scan_ts = scan.get("ts") or datetime.now(timezone.utc).isoformat()
    coverage = (scan.get("meta") or {}).get("coverage") or {}

    result = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "scan_timestamp": scan_ts,
        "paper_trading_only": True,
        "disclaimer": PAPER_BANNER,
        "manual_checks_remaining": [
            "chart read",
            "news and announcements",
            "earnings",
            "halt / suspension on the day",
        ],
        "thresholds": {
            "min_market_cap_aud": MIN_MARKET_CAP_AUD,
            "min_median_dollar_volume_aud": MIN_MEDIAN_DOLLAR_VOLUME_AUD,
            "min_price_aud": MIN_PRICE_AUD,
            "shortlist_max": SHORTLIST_MAX,
            "shortlist_max_per_sector": SHORTLIST_MAX_PER_SECTOR,
        },
        "price_basis": (bars or {}).get("basis", "yahoo_split_adjusted_no_dividend"),
        "market_cap_status": "unknown",
        "eligible_count": 0,
        "known_market_cap_count": 0,
        "exclusion_counts": {},
        "signals": [],
        "shortlist": [],
        "failed_breakdown_log": [],
        "notes": [],
    }

    if not bars or not bars.get("tickers"):
        result["market_cap_status"] = "bars_unavailable"
        result["notes"].append(
            "Daily high/low bars were not available, so entry checks could not be run. "
            "The paper shortlist is empty for that reason, not because no share qualified."
        )
        return result

    known_mc = sum(1 for s in stocks.values() if s.get("mc"))
    result["known_market_cap_count"] = known_mc
    scanned = len(stocks)
    if market_caps_unavailable(known_mc, scanned, MARKET_CAP_UNAVAILABLE_KNOWN_RATIO):
        result["market_cap_status"] = "unavailable"
        result["notes"].append(
            f"MARKET CAP DATA UNAVAILABLE: known market cap for {known_mc} of {scanned} "
            "scanned shares. Eligibility requires a known market cap of at least "
            f"A${MIN_MARKET_CAP_AUD/1e6:.0f}M, so the paper shortlist was not produced "
            "as an unfiltered list."
        )
        # Still record exclusion counts so the failure is visible.
    else:
        result["market_cap_status"] = "ok"
        carried = sum(1 for s in stocks.values() if s.get("mc_src") == "carried_forward")
        if carried:
            result["notes"].append(
                f"{carried} market cap(s) were reused from an earlier scan and are labelled "
                "with their as-of date."
            )

    last_dates = []
    frames = {}
    for ticker in bars.get("tickers") or {}:
        frame = bars_frame(bars, ticker)
        if frame is None or frame.empty:
            continue
        frames[ticker] = frame
        last_dates.append(frame.index[-1])
    latest_session = latest_session_date(last_dates)
    result["latest_session"] = latest_session.strftime("%Y-%m-%d") if latest_session is not None else None

    track1 = _track1_codes(scan)
    reasons = []
    eligible_rows = []
    failed_log = []

    universe = sorted(set(stocks) | set(frames))
    for ticker in universe:
        stock = stocks.get(ticker, {"t": ticker, "n": ticker, "s": "Unknown", "mc": 0})
        frame = frames.get(ticker)
        is_ordinary, ordinary_reason = classify_security(
            ticker,
            yahoo_name=stock.get("n"),
            long_name=stock.get("nl"),
            quote_type=stock.get("qt"),
            asx_name=stock.get("an"),
            gics=stock.get("gics"),
        )
        if frame is None:
            reasons.append("missing_price_history")
            continue

        close = frame["close"]
        volume = frame["volume"] if "volume" in frame else pd.Series(dtype="float64")
        low = frame["low"] if "low" in frame else pd.Series(dtype="float64")
        high = frame["high"] if "high" in frame else pd.Series(dtype="float64")
        price = float(close.iloc[-1])
        last_trade = close.index[-1]
        last_volume = None
        if not volume.empty and pd.notna(volume.iloc[-1]):
            last_volume = float(volume.iloc[-1])
        mdv = median_dollar_volume(close, volume) if not volume.empty else None
        mc = stock.get("mc") or 0
        mc_known = bool(mc)
        reason = eligibility_reason(
            is_ordinary=is_ordinary,
            ordinary_reason=ordinary_reason,
            market_cap=float(mc) if mc else None,
            market_cap_known=mc_known,
            median_dollar_vol=mdv,
            price=price,
            last_trade_date=last_trade,
            latest_session=latest_session,
        )
        if reason is None and (last_volume is None or last_volume <= 0):
            # A latest-session bar with no volume is treated as no trade.
            reason = "stale_or_suspended"
        reasons.append(reason)
        if reason is not None:
            continue

        row_base = {
            "code": ticker,
            "name": stock.get("n") or ticker,
            "sector": sector_bucket(stock.get("s")),
            "market_cap": mc,
            "market_cap_asof": stock.get("mc_asof"),
            "market_cap_source": stock.get("mc_src") or "yahoo",
            "median_daily_value": mdv,
            "price": price,
            "adv20": avg_dollar_volume(close, volume) if not volume.empty else None,
        }

        nh = new_high_signal(close)
        pb = pullback_signal(close, low) if not low.empty else None
        triggers = []
        if nh is True:
            triggers.append("252-day new high")
        if pb is True:
            triggers.append("first pullback to 20-day average")
        insufficient = []
        if nh is None:
            insufficient.append("252-day new high")
        if pb is None:
            insufficient.append("first pullback to 20-day average")

        if triggers:
            near = near_252_high(close)
            signal = {
                **row_base,
                "entry_checks": triggers,
                "near_252_high": near,
                "on_track1": ticker in track1,
                "next_earnings_date": "not available",
                "insufficient_history_for": insufficient,
            }
            eligible_rows.append(signal)

        fb = weekly_failed_breakdowns(high, low, close) if not high.empty and not low.empty else None
        if fb and fb.get("triggered"):
            failed_log.append({
                "code": ticker,
                "name": stock.get("n") or ticker,
                "sector": sector_bucket(stock.get("s")),
                "week_ending": fb["week_ending"],
                "week_low": fb["week_low"],
                "week_close": fb["week_close"],
                "prior_20w_low": fb["prior_low"],
                "log_only": True,
            })

    result["exclusion_counts"] = count_reasons(reasons)
    result["eligible_count"] = result["exclusion_counts"].get("eligible", 0)
    result["signals"] = eligible_rows

    if result["market_cap_status"] == "unavailable":
        result["shortlist"] = []
        result["failed_breakdown_log"] = []
        result["notes"].append(
            "Failed-breakdown log was also withheld because market-cap eligibility could not be applied."
        )
        return result

    shortlist = rank_shortlist(eligible_rows)
    if fetch_earnings:
        for row in shortlist:
            row["next_earnings_date"] = _earnings_date(row["code"])
    result["shortlist"] = shortlist
    result["failed_breakdown_log"] = failed_log
    if coverage.get("not_downloaded") or coverage.get("empty_history"):
        result["notes"].append(
            f"Scan coverage: {coverage.get('downloaded', '?')} downloaded, "
            f"{coverage.get('not_downloaded', 0)} not downloaded, "
            f"{coverage.get('empty_history', 0)} empty histories."
        )
    return result


def _fmt_mcap(val) -> str:
    if not val:
        return "—"
    if val >= 1_000_000_000:
        return f"${val / 1_000_000_000:.1f}B"
    if val >= 1_000_000:
        return f"${val / 1_000_000:.0f}M"
    return f"${val:,.0f}"


def _fmt_money(val) -> str:
    if val is None:
        return "—"
    if val >= 1_000_000:
        return f"${val / 1_000_000:.2f}M"
    if val >= 1_000:
        return f"${val / 1_000:.0f}K"
    return f"${val:,.0f}"


def format_paper_markdown(paper: dict) -> str:
    parts = []
    scan_date = (paper.get("scan_timestamp") or "")[:10]
    parts.append(f"## Paper-trading shortlist — {scan_date}")
    parts.append("")
    parts.append(f"**{paper.get('disclaimer', PAPER_BANNER)}**")
    parts.append("")
    parts.append(
        "Chart read, news and earnings checks are still manual. "
        "Being eligible or shortlisted never triggers a buy."
    )
    parts.append("")
    parts.append(
        f"**Latest session:** {paper.get('latest_session') or 'unknown'} | "
        f"**Eligible shares:** {paper.get('eligible_count', 0)} | "
        f"**Known market cap:** {paper.get('known_market_cap_count', 0)} | "
        f"**Signals:** {len(paper.get('signals') or [])} | "
        f"**Shortlist:** {len(paper.get('shortlist') or [])} "
        f"(max {SHORTLIST_MAX}, max {SHORTLIST_MAX_PER_SECTOR} per sector)"
    )
    parts.append("")
    parts.append(f"**Market cap status:** {paper.get('market_cap_status')}")
    parts.append("")
    parts.append(f"**Price basis for entry checks:** {paper.get('price_basis')}")
    parts.append("")

    for note in paper.get("notes") or []:
        parts.append(f"> {note}")
        parts.append("")

    counts = paper.get("exclusion_counts") or {}
    if counts:
        parts.append("**Eligibility exclusion counts:**")
        parts.append("")
        for reason, n in counts.items():
            parts.append(f"- {reason}: {n}")
        parts.append("")

    shortlist = paper.get("shortlist") or []
    parts.append(f"### Shortlist ({len(shortlist)})")
    parts.append("")
    if paper.get("market_cap_status") == "unavailable":
        parts.append("No shortlist was produced because market caps were unavailable.")
        parts.append("")
    elif not shortlist:
        parts.append("No eligible share triggered an entry check today.")
        parts.append("")
    else:
        parts.append(
            "| Date | Code | Name | Sector | Market cap | Median daily value | "
            "Entry check | Near-high tag | Track 1 tag | Next earnings date |"
        )
        parts.append("|" + "|".join(["---"] * 10) + "|")
        date = paper.get("latest_session") or scan_date
        for row in shortlist:
            mc = _fmt_mcap(row.get("market_cap"))
            if row.get("market_cap_source") == "carried_forward":
                mc += f" (reused {row.get('market_cap_asof')})"
            near = row.get("near_252_high")
            near_s = "yes" if near is True else ("no" if near is False else "not available")
            parts.append(
                f"| {date} | **{row['code']}** | {str(row.get('name', ''))[:28]} | "
                f"{row.get('sector', 'Unknown')} | {mc} | {_fmt_money(row.get('median_daily_value'))} | "
                f"{', '.join(row.get('entry_checks') or [])} | {near_s} | "
                f"{'yes' if row.get('on_track1') else 'no'} | "
                f"{row.get('next_earnings_date') or 'not available'} |"
            )
        parts.append("")

    log_rows = paper.get("failed_breakdown_log") or []
    parts.append(f"### Weekly failed breakdowns — log only ({len(log_rows)})")
    parts.append("")
    parts.append(
        "These are not shortlist entries and do not count towards the paper portfolio. "
        "A completed week's low was below the lowest low of the prior 20 completed weeks, "
        "and that week's close finished back above that level."
    )
    parts.append("")
    if not log_rows:
        parts.append("None logged.")
        parts.append("")
    else:
        parts.append("| Code | Name | Sector | Week ending | Week low | Week close | Prior 20-week low |")
        parts.append("|" + "|".join(["---"] * 7) + "|")
        for row in log_rows:
            parts.append(
                f"| **{row['code']}** | {str(row.get('name', ''))[:28]} | {row.get('sector')} | "
                f"{row.get('week_ending')} | {row.get('week_low'):.4f} | {row.get('week_close'):.4f} | "
                f"{row.get('prior_20w_low'):.4f} |"
            )
        parts.append("")

    parts.append(
        "*Paper trading only. Not personal financial advice. "
        "Track 2 below is information only and is not used for this shortlist.*"
    )
    parts.append("")
    return "\n".join(parts)


def write_paper_outputs(scan_path: str, output_dir: str, *, fetch_earnings: bool = True) -> dict:
    scan = _load_json(Path(scan_path))
    bars = load_daily_bars(output_dir)
    paper = build_paper_shortlist(scan, bars, fetch_earnings=fetch_earnings)
    out_json = Path(output_dir) / "paper_shortlist.json"
    out_json.write_text(json.dumps(paper, indent=2, default=str))
    log.info(f"Wrote {out_json}")
    return paper


def main():
    scan_path = os.environ.get("SCAN_OUTPUT", "docs/data/asx_momentum_data.json")
    output_dir = os.environ.get("OUTPUT_DIR", str(Path(scan_path).parent))
    fetch_earnings = os.environ.get("FETCH_EARNINGS", "true").lower() == "true"
    paper = write_paper_outputs(scan_path, output_dir, fetch_earnings=fetch_earnings)
    print(format_paper_markdown(paper))
    print(
        f"Eligible: {paper.get('eligible_count')}  "
        f"Known mcap: {paper.get('known_market_cap_count')}  "
        f"Shortlist: {len(paper.get('shortlist') or [])}"
    )


if __name__ == "__main__":
    main()
