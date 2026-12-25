#!/usr/bin/env python3
"""
ASX Momentum Screener — CI Scanner (v2)
========================================
Designed to run headless in GitHub Actions. Scans all ASX stocks,
computes momentum scores with granular breakdowns, and outputs
size-optimised JSON for the GitHub Pages frontend.

Full granular data (weekly/monthly/quarterly returns) is included only
for stocks scoring 3+ or flagged as uptrend. All other stocks get
summary stats only. This keeps the output under ~5MB for fast page loads.
"""

import gzip
import io
import json
import math
import os
import sys
import time
import logging
import random
from datetime import datetime, timezone
from pathlib import Path

# Local modules live next to this file.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from market_cap import (  # noqa: E402
    carry_forward_market_cap,
    info_payload_is_usable,
    market_cap_from_info,
)
from paper_config import BARS_SESSIONS_TO_KEEP, CARRY_FORWARD_MAX_AGE_DAYS  # noqa: E402

try:
    import yfinance as yf
    import pandas as pd
    import numpy as np
    import requests
except ImportError:
    print("pip install yfinance requests pandas numpy")
    print("(pandas>=2.2 required for the 'ME'/'QE' resample aliases used below)")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MIN_PRICE = float(os.environ.get("MIN_PRICE", "0.10"))
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "docs/data")
HISTORY_PERIOD = "5y"
GRANULAR_THRESHOLD = 3  # Include full granular data for stocks scoring >= this

# Vendor directory token — supply via env (or GitHub Actions secret), never
# commit. If unset, the ASX CSV fallback is used directly.
ASX_DIRECTORY_TOKEN = os.environ.get("ASX_DIRECTORY_TOKEN", "")

# Download retry/backoff
DOWNLOAD_RETRIES = int(os.environ.get("DOWNLOAD_RETRIES", "3"))
DOWNLOAD_BACKOFF = float(os.environ.get("DOWNLOAD_BACKOFF", "2.0"))

STANDARD_PERIODS = [
    ("1wk", 7, 5), ("1mo", 30, 21), ("3mo", 91, 63), ("6mo", 182, 126),
    ("1yr", 365, 252), ("2yr", 730, 504), ("3yr", 1095, 756), ("5yr", 1825, 1260),
]

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("scan")


# ---------------------------------------------------------------------------
# Ticker list
# ---------------------------------------------------------------------------

def _parse_market_cap(value) -> float | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip().replace(",", "")
    if not text or text in {"--", "-", "n/a", "N/A", "None"}:
        return None
    try:
        cap = float(text)
    except ValueError:
        return None
    if cap <= 0:
        return None
    return cap


def _read_asx_table(url: str) -> pd.DataFrame | None:
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    if resp.status_code != 200:
        log.warning(f"ASX directory HTTP {resp.status_code} from {url.split('/')[2]}")
        return None
    text = resp.text
    if "ASXListedCompanies" in url:
        lines = text.strip().split('\n')
        text = '\n'.join(lines[2:]) if len(lines) > 2 else text
    return pd.read_csv(io.StringIO(text))


def is_listed_asx_code(code: str) -> bool:
    """ASX codes are up to 5 characters and may include digits, e.g. A2M and 360."""
    return bool(code) and len(code) <= 5 and code.isalnum()


def _directory_from_frame(df: pd.DataFrame) -> tuple[list[str], dict[str, dict]]:
    code_col = [c for c in df.columns if 'code' in c.lower() or 'symbol' in c.lower()]
    name_col = [c for c in df.columns if 'name' in c.lower() or 'company' in c.lower()]
    gics_col = [c for c in df.columns if 'gics' in c.lower() or 'industry' in c.lower()]
    mcap_col = [c for c in df.columns if 'market' in c.lower() and 'cap' in c.lower()]
    tickers = []
    directory = {}
    if not code_col:
        return tickers, directory
    for _, row in df.iterrows():
        code = str(row[code_col[0]]).strip() if pd.notna(row[code_col[0]]) else ""
        if not is_listed_asx_code(code):
            continue
        tickers.append(code)
        directory[code] = {
            "asx_name": str(row[name_col[0]]).strip() if name_col and pd.notna(row[name_col[0]]) else "",
            "gics": str(row[gics_col[0]]).strip() if gics_col and pd.notna(row[gics_col[0]]) else "",
            "market_cap": _parse_market_cap(row[mcap_col[0]]) if mcap_col else None,
        }
    return tickers, directory


def fetch_asx_directory() -> tuple[list[str], dict[str, dict]]:
    """Return ASX tickers plus company name, GICS, and market cap when available.

    The public Markit directory file includes market cap and does not need a
    token. The older ASX CSV is kept as the ticker-universe fallback so ETFs
    and other listed lines still appear in Track 1 / Track 2.
    """
    log.info("Fetching ASX ticker list...")

    csv_urls = ["https://www.asx.com.au/asx/research/ASXListedCompanies.csv"]
    markit_urls = ["https://asx.api.markitdigital.com/asx-research/1.0/companies/directory/file"]
    if ASX_DIRECTORY_TOKEN:
        markit_urls.insert(
            0,
            "https://asx.api.markitdigital.com/asx-research/1.0/companies/"
            f"directory/file?access_token={ASX_DIRECTORY_TOKEN}",
        )
    else:
        log.info("ASX_DIRECTORY_TOKEN not set — trying the public Markit directory file")

    tickers: list[str] = []
    directory: dict[str, dict] = {}

    for url in csv_urls + markit_urls:
        try:
            df = _read_asx_table(url)
            if df is None:
                continue
            got_tickers, got_dir = _directory_from_frame(df)
            if not got_tickers:
                continue
            log.info(f"Got {len(got_tickers)} rows from {url.split('/')[2]}")
            if not tickers:
                tickers, directory = got_tickers, got_dir
            else:
                for code, meta in got_dir.items():
                    current = directory.setdefault(code, {"asx_name": "", "gics": "", "market_cap": None})
                    if meta.get("asx_name") and not current.get("asx_name"):
                        current["asx_name"] = meta["asx_name"]
                    if meta.get("gics") and not current.get("gics"):
                        current["gics"] = meta["gics"]
                    if meta.get("market_cap") and not current.get("market_cap"):
                        current["market_cap"] = meta["market_cap"]
                    if code not in tickers:
                        tickers.append(code)
                        directory[code] = meta
        except Exception as e:
            log.warning(f"Failed: {url} — {e}")

    known_mc = sum(1 for meta in directory.values() if meta.get("market_cap"))
    log.info(f"Directory market cap known for {known_mc}/{len(directory)} codes")
    if tickers:
        return tickers, directory

    cache = Path("asx_tickers_cache.json")
    if cache.exists():
        cached = json.loads(cache.read_text())
        if isinstance(cached, dict) and "tickers" in cached:
            return cached["tickers"], cached.get("directory", {})
        return cached, {}

    log.error("Could not fetch ASX ticker list")
    sys.exit(1)


def fetch_asx_tickers() -> list[str]:
    tickers, _ = fetch_asx_directory()
    return tickers


# ---------------------------------------------------------------------------
# Granular analysis
# ---------------------------------------------------------------------------

def period_returns(close: pd.Series, freq: str) -> list[dict]:
    if close.empty or len(close) < 2:
        return []
    resampled = close.resample(freq).last().dropna()
    if len(resampled) < 2:
        return []
    results = []
    for i in range(1, len(resampled)):
        p = resampled.iloc[i - 1]
        c = resampled.iloc[i]
        r = (c - p) / p if p != 0 else 0
        if pd.isna(r) or np.isinf(r):
            continue
        results.append({
            "pe": resampled.index[i].strftime("%Y-%m-%d"),
            "r": round(float(r), 5),
            "p": bool(r > 0),
        })
    results.reverse()
    return results


def streaks(rets: list[dict]) -> dict:
    if not rets:
        return {"cs": 0, "lps": 0, "lns": 0, "tp": 0, "tt": 0, "pr": 0, "apr": 0, "anr": 0}

    total = len(rets)
    pos = [r for r in rets if r["p"]]
    neg = [r for r in rets if not r["p"]]

    cs = 0
    if rets:
        ip = rets[0]["p"]
        for r in rets:
            if r["p"] == ip:
                cs += 1
            else:
                break
        if not ip:
            cs = -cs

    lps = lns = cp = cn = 0
    for r in reversed(rets):
        if r["p"]:
            cp += 1; cn = 0; lps = max(lps, cp)
        else:
            cn += 1; cp = 0; lns = max(lns, cn)

    return {
        "cs": cs, "lps": lps, "lns": lns,
        "tp": len(pos), "tt": total,
        "pr": round(len(pos) / total, 3) if total else 0,
        "apr": round(sum(r["r"] for r in pos) / len(pos), 5) if pos else 0,
        "anr": round(sum(r["r"] for r in neg) / len(neg), 5) if neg else 0,
    }


def windowed_stats(rets: list[dict], windows: list[int]) -> dict:
    return {str(w): streaks(rets[:w] if w <= len(rets) else rets) for w in windows}


# ---------------------------------------------------------------------------
# Stock analysis (operates on pre-downloaded data)
# ---------------------------------------------------------------------------

def analyse_stock(ticker: str, close: pd.Series, volume: pd.Series | None) -> dict | None:
    """Analyse a single stock from pre-downloaded price data."""
    if close.empty or len(close) < 5:
        return None

    close = close.dropna()
    if len(close) < 5:
        return None

    price = close.iloc[-1]
    if price < MIN_PRICE:
        return None

    now = close.index[-1]

    # Standard periods — collect boundary prices
    boundary_prices = {"now": float(price)}
    for label, cal, td in STANDARD_PERIODS:
        mask = close.index <= (now - pd.Timedelta(days=cal))
        if not mask.any():
            boundary_prices[label] = None
            continue
        bp = close[mask].iloc[-1]
        if pd.isna(bp) or np.isinf(bp) or bp <= 0:
            boundary_prices[label] = None
        else:
            boundary_prices[label] = float(bp)

    # Cumulative returns
    periods = {}
    daily_avg = {}
    for label, cal, td in STANDARD_PERIODS:
        bp = boundary_prices.get(label)
        if bp is None:
            periods[label] = None
            daily_avg[label] = None
            continue
        ret = (price - bp) / bp
        if pd.isna(ret) or np.isinf(ret):
            periods[label] = None
            daily_avg[label] = None
            continue
        periods[label] = round(float(ret), 5)
        if td > 0 and ret > -1:
            da = (1 + ret) ** (1 / td) - 1
            daily_avg[label] = round(float(da), 6) if not (pd.isna(da) or np.isinf(da)) else 0
        else:
            daily_avg[label] = 0

    # Segment returns
    SEGMENTS = [
        ("1wk",  "now",  "1wk",  5),
        ("1mo",  "1wk",  "1mo",  16),
        ("3mo",  "1mo",  "3mo",  42),
        ("6mo",  "3mo",  "6mo",  63),
        ("1yr",  "6mo",  "1yr",  126),
        ("2yr",  "1yr",  "2yr",  252),
        ("3yr",  "2yr",  "3yr",  252),
        ("5yr",  "3yr",  "5yr",  504),
    ]

    segments = {}
    seg_daily = {}
    for seg_label, end_key, start_key, seg_td in SEGMENTS:
        end_price = boundary_prices.get(end_key)
        start_price = boundary_prices.get(start_key)
        if end_price is None or start_price is None or start_price <= 0:
            segments[seg_label] = None
            seg_daily[seg_label] = None
            continue
        seg_ret = (end_price - start_price) / start_price
        if pd.isna(seg_ret) or np.isinf(seg_ret):
            segments[seg_label] = None
            seg_daily[seg_label] = None
            continue
        segments[seg_label] = round(float(seg_ret), 5)
        if seg_td > 0 and seg_ret > -1:
            sda = (1 + seg_ret) ** (1 / seg_td) - 1
            seg_daily[seg_label] = round(float(sda), 6) if not (pd.isna(sda) or np.isinf(sda)) else 0
        else:
            seg_daily[seg_label] = 0

    # Scores
    all_seg = ["1wk", "1mo", "3mo", "6mo", "1yr", "2yr", "3yr", "5yr"]
    core_seg = ["1wk", "1mo", "3mo", "6mo", "1yr"]
    mscore = sum(1 for s in core_seg if segments.get(s) is not None and segments[s] > 0)
    tscore = sum(1 for s in all_seg if segments.get(s) is not None and segments[s] > 0)

    # Flags
    flags = []
    if all(segments.get(s) is not None and segments[s] > 0 for s in core_seg):
        flags.append("CU")
    if "CU" in flags and all(segments.get(s) is not None and segments[s] > 0 for s in ["2yr", "3yr"]):
        flags.append("EU")

    accel = [seg_daily.get(s) for s in ["1yr", "6mo", "3mo", "1mo", "1wk"]]
    ac = [d for d in accel if d is not None]
    if len(ac) >= 3 and all(ac[i] < ac[i+1] for i in range(len(ac)-1)):
        flags.append("AC")

    # Price levels
    y1 = close.tail(252) if len(close) >= 252 else close
    h52 = float(y1.max())
    l52 = float(y1.min())
    h5y = float(close.max())

    # Volume
    v20 = 0
    if volume is not None and len(volume) >= 20:
        v20 = int(volume.tail(20).mean())

    # Granular breakdowns
    wr = period_returns(close, 'W')
    mr = period_returns(close, 'ME')
    qr = period_returns(close, 'QE')

    if wr:
        ws52 = streaks(wr[:52])
        if ws52["cs"] >= 8:
            flags.append("HS")
        if ws52["cs"] <= -6:
            flags.append("CS")
        if ws52["pr"] >= 0.70:
            flags.append("CW")

    wstats = windowed_stats(wr, [13, 26, 52, 104, 260])
    mstats = windowed_stats(mr, [3, 6, 12, 24, 36, 60])
    qstats = windowed_stats(qr, [4, 8, 12, 20])

    result = {
        "t": ticker, "n": ticker, "pr": round(float(price), 4),
        "s": "Unknown", "mc": 0,
        "p": periods, "da": daily_avg,
        "seg": segments, "sda": seg_daily,
        "ms": mscore, "ts": tscore, "pp": tscore,
        "f": flags,
        "h52": round(h52, 4), "l52": round(l52, 4),
        "h5y": round(h5y, 4),
        "pfh": round((price - h52) / h52, 4) if h52 > 0 else 0,
        "pf5h": round((price - h5y) / h5y, 4) if h5y > 0 else 0,
        "v20": v20,
        "ws": wstats, "mos": mstats, "qs": qstats,
    }

    include_granular = tscore >= GRANULAR_THRESHOLD or "CU" in flags
    if include_granular:
        result["wr"] = wr
        result["mr"] = mr
        result["qr"] = qr

    return result


def _apply_info_fields(result: dict, info: dict, last_price: float | None) -> None:
    short = info.get("shortName") or info.get("longName")
    if isinstance(short, str) and short.strip():
        result["n"] = short.strip()
    long_name = info.get("longName")
    if isinstance(long_name, str) and long_name.strip():
        result["nl"] = long_name.strip()
    sector = info.get("sector")
    if isinstance(sector, str) and sector.strip():
        result["s"] = sector.strip()
    quote_type = info.get("quoteType")
    if isinstance(quote_type, str) and quote_type.strip():
        result["qt"] = quote_type.strip()
    cap, source = market_cap_from_info(info, last_price=last_price)
    # Keep a known ASX directory value; Yahoo is a fallback, not a replacement.
    if cap is not None and not result.get("mc"):
        result["mc"] = cap
        result["mc_src"] = source
        result["mc_asof"] = datetime.now(timezone.utc).date().isoformat()
        result["mc_known"] = True


def fetch_info_batch(tickers: list[str], results: dict, previous: dict | None = None) -> dict:
    """Fetch name/sector/market_cap/quote type for qualifying stocks.

    Incomplete Yahoo payloads (truthy stubs with no name or market cap) are
    treated as failures. Missing market caps may be reused from a recent
    previous scan; reused values keep their as-of date and a carried_forward
    label. Returns coverage counters rather than a single failure integer.
    """
    log.info(f"Fetching info for {len(tickers)} qualifying stocks...")
    failures = 0
    incomplete = 0
    done = 0
    consecutive_bad = 0
    yahoo_blocked = False
    scan_ts = datetime.now(timezone.utc).isoformat()

    for t in tickers:
        result = results.get(t)
        if result is None:
            continue
        last_price = result.get("pr")
        info = None
        if not yahoo_blocked:
            ticker_obj = yf.Ticker(f"{t}.AX")
            for attempt in range(1, 3):
                try:
                    info = ticker_obj.info
                    if info_payload_is_usable(info):
                        consecutive_bad = 0
                        break
                    incomplete += 1
                    info = None
                    log.debug(f"incomplete info payload for {t} (attempt {attempt})")
                except Exception as e:
                    info = None
                    log.debug(f"info fetch failed for {t}: {e}")
                time.sleep(0.4 * attempt)
            if info is None:
                failures += 1
                consecutive_bad += 1
                # Chart-backed fallbacks still work when quoteSummary/crumb fails.
                try:
                    fi = ticker_obj.fast_info
                    qt = getattr(fi, "quote_type", None)
                    if qt and not result.get("qt"):
                        result["qt"] = str(qt)
                    if not result.get("mc"):
                        fi_cap = getattr(fi, "market_cap", None)
                        if fi_cap:
                            result["mc"] = float(fi_cap)
                            result["mc_src"] = "yahoo_fast_info"
                            result["mc_asof"] = datetime.now(timezone.utc).date().isoformat()
                            result["mc_known"] = True
                except Exception as e:
                    log.debug(f"fast_info fallback failed for {t}: {e}")
                try:
                    md = ticker_obj.history_metadata or {}
                    if md.get("instrumentType") and not result.get("qt"):
                        result["qt"] = md.get("instrumentType")
                    if md.get("shortName") and result.get("n") in (None, t, result.get("an")):
                        result["n"] = md.get("shortName")
                    if md.get("longName") and not result.get("nl"):
                        result["nl"] = md.get("longName")
                except Exception as e:
                    log.debug(f"history_metadata fallback failed for {t}: {e}")
                if consecutive_bad >= 25 and done < 40:
                    yahoo_blocked = True
                    log.error(
                        "Yahoo company info looks unavailable "
                        f"({consecutive_bad} consecutive incomplete/failed lookups). "
                        "Market caps already loaded from the ASX directory are kept; "
                        "remaining names will use directory, fast_info, or labelled carry-forward values."
                    )
            else:
                _apply_info_fields(result, info, last_price)

        if not result.get("mc"):
            prev = (previous or {}).get(t)
            if prev and not prev.get("mc_asof") and prev.get("mc"):
                prev = {**prev, "scan_ts": prev.get("scan_ts")}
            cap, asof, source = carry_forward_market_cap(
                prev,
                asof_now=datetime.now(timezone.utc),
                max_age_days=CARRY_FORWARD_MAX_AGE_DAYS,
            )
            if cap is not None:
                result["mc"] = cap
                result["mc_src"] = source
                result["mc_asof"] = asof
                result["mc_known"] = True
                if prev:
                    if result.get("n") in (None, t) and prev.get("n"):
                        result["n"] = prev["n"]
                    if result.get("s") in (None, "", "Unknown") and prev.get("s"):
                        result["s"] = prev["s"]
                    if not result.get("qt") and prev.get("qt"):
                        result["qt"] = prev["qt"]
                    if not result.get("nl") and prev.get("nl"):
                        result["nl"] = prev["nl"]

        if not result.get("mc"):
            result["mc"] = 0
            result["mc_known"] = False
            result["mc_src"] = None
            result["mc_asof"] = None

        done += 1
        if done % 100 == 0:
            known = sum(1 for r in results.values() if r.get("mc"))
            log.info(
                f"Info: {done}/{len(tickers)} ({failures} failures, "
                f"{incomplete} incomplete payloads, {known} known mcap so far)"
            )
            time.sleep(1)  # Light throttle

    # Directory blanks such as SDF="--" can still be filled from chart-backed fast_info.
    missing_caps = [t for t, r in results.items() if not r.get("mc")]
    if missing_caps:
        log.info(f"Trying fast_info market cap for {len(missing_caps)} names still missing a value...")
        for t in missing_caps:
            result = results[t]
            try:
                fi_cap = yf.Ticker(f"{t}.AX").fast_info.market_cap
                if fi_cap:
                    result["mc"] = float(fi_cap)
                    result["mc_src"] = "yahoo_fast_info"
                    result["mc_asof"] = datetime.now(timezone.utc).date().isoformat()
                    result["mc_known"] = True
            except Exception as e:
                log.debug(f"fast_info market cap failed for {t}: {e}")

    known = sum(1 for r in results.values() if r.get("mc"))
    missing = len(results) - known
    carried = sum(1 for r in results.values() if r.get("mc_src") == "carried_forward")
    if failures or missing:
        log.warning(
            f"Info unavailable for {failures}/{len(tickers)} stocks; "
            f"market cap known for {known}/{len(results)}, missing {missing}, "
            f"carried forward {carried}"
        )
    if known == 0:
        log.error(
            "MARKET CAP DATA UNAVAILABLE: every scanned share has a blank market cap. "
            "Paper-trading eligibility cannot apply the size test until this is fixed."
        )
    return {
        "info_failures": failures,
        "info_incomplete": incomplete,
        "mcap_known": known,
        "mcap_missing": missing,
        "mcap_carried_forward": carried,
        "yahoo_info_blocked": yahoo_blocked,
        "scan_ts": scan_ts,
    }


# ---------------------------------------------------------------------------
# Batch download + scan
# ---------------------------------------------------------------------------

def download_batch_with_retry(batch: list[str]):
    """Download one batch with exponential backoff + jitter. Returns a
    DataFrame on success, or None if every attempt failed or came back empty."""
    for attempt in range(1, DOWNLOAD_RETRIES + 1):
        try:
            data = yf.download(
                batch,
                period=HISTORY_PERIOD,
                # Keep Yahoo Close/High/Low/Open (split-adjusted, not dividend-adjusted)
                # for paper-trading checks. Momentum scoring still uses Adj Close,
                # which matches the previous auto_adjust=True Close series.
                auto_adjust=False,
                threads=True,
                progress=False,
            )
            if not data.empty:
                return data
            log.warning(f"  attempt {attempt}/{DOWNLOAD_RETRIES}: empty response")
        except Exception as e:
            log.warning(f"  attempt {attempt}/{DOWNLOAD_RETRIES} failed: {e}")
        if attempt < DOWNLOAD_RETRIES:
            delay = DOWNLOAD_BACKOFF * (2 ** (attempt - 1)) + random.uniform(0, 1)
            time.sleep(delay)
    return None


def _field_frame(data: pd.DataFrame, field: str, batch: list[str]) -> pd.DataFrame:
    """Extract one Yahoo field as a ticker-column frame."""
    if isinstance(data.columns, pd.MultiIndex):
        level0 = data.columns.get_level_values(0)
        if field in level0:
            return data[field]
        return pd.DataFrame()
    if len(batch) == 1 and field in data.columns:
        return pd.DataFrame({batch[0]: data[field]})
    return pd.DataFrame()


def _concat_field(store: pd.DataFrame, piece: pd.DataFrame) -> pd.DataFrame:
    if piece is None or piece.empty:
        return store
    if store.empty:
        return piece.copy()
    return pd.concat([store, piece], axis=1)


def write_daily_bars(path: str, frames: dict[str, pd.DataFrame], sessions: int = BARS_SESSIONS_TO_KEEP) -> None:
    """Write a compact rolling OHLCV file. Split-adjusted, not dividend-adjusted."""
    all_dates = set()
    trimmed = {}
    for ticker, frame in frames.items():
        if frame is None or frame.empty:
            continue
        tail = frame.tail(sessions)
        trimmed[ticker] = tail
        all_dates.update(pd.Timestamp(d).strftime("%Y-%m-%d") for d in tail.index)
    dates = sorted(all_dates)[-sessions:]
    tickers = {}
    for ticker, frame in trimmed.items():
        by_date = {
            pd.Timestamp(idx).strftime("%Y-%m-%d"): row
            for idx, row in frame.iterrows()
        }
        rows = []
        for d in dates:
            row = by_date.get(d)
            if row is None:
                rows.append([None, None, None, None, None])
            else:
                def _num(v, nd=4):
                    if v is None or pd.isna(v):
                        return None
                    return round(float(v), nd)
                vol = row.get("volume")
                rows.append([
                    _num(row.get("open")),
                    _num(row.get("high")),
                    _num(row.get("low")),
                    _num(row.get("close")),
                    None if vol is None or pd.isna(vol) else int(vol),
                ])
        tickers[ticker] = {
            "o": [r[0] for r in rows],
            "h": [r[1] for r in rows],
            "l": [r[2] for r in rows],
            "c": [r[3] for r in rows],
            "v": [r[4] for r in rows],
        }
    payload = {
        "basis": "yahoo_split_adjusted_no_dividend",
        "basis_note": (
            "Yahoo Close/High/Low/Open with auto_adjust=False. These prices are "
            "split-adjusted and not dividend-adjusted. Momentum scores in the "
            "snapshot still use dividend-and-split-adjusted closes."
        ),
        "sessions_kept": sessions,
        "dates": dates,
        "tickers": tickers,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    size_mb = os.path.getsize(path) / 1024 / 1024
    log.info(f"Wrote daily bars {path} ({size_mb:.2f} MB, {len(tickers)} tickers, {len(dates)} sessions)")


def run_scan(
    tickers: list[str],
    directory: dict[str, dict] | None = None,
    previous: dict | None = None,
) -> tuple[list[dict], dict, dict[str, pd.DataFrame]]:
    total = len(tickers)
    download_batch = int(os.environ.get("DOWNLOAD_BATCH", "200"))
    log.info(f"Batch downloading {total} tickers in groups of {download_batch} ({HISTORY_PERIOD} history)...")

    t0 = time.time()
    directory = directory or {}

    # Convert to Yahoo Finance format
    yf_tickers = [f"{t}.AX" for t in tickers]

    # Download all price data in large batches using yf.download()
    all_adj_close = pd.DataFrame()
    all_close = pd.DataFrame()
    all_open = pd.DataFrame()
    all_high = pd.DataFrame()
    all_low = pd.DataFrame()
    all_volume = pd.DataFrame()
    failed_batches = 0
    empty_history = 0

    for batch_start in range(0, len(yf_tickers), download_batch):
        batch = yf_tickers[batch_start:batch_start + download_batch]
        batch_num = batch_start // download_batch + 1
        total_batches = (len(yf_tickers) + download_batch - 1) // download_batch
        log.info(f"Downloading batch {batch_num}/{total_batches} ({len(batch)} tickers)...")

        data = download_batch_with_retry(batch)
        if data is None:
            log.warning(
                f"Batch {batch_num} dropped after {DOWNLOAD_RETRIES} attempts "
                f"({len(batch)} tickers lost)"
            )
            failed_batches += 1
        else:
            close_piece = _field_frame(data, "Close", batch)
            adj_piece = _field_frame(data, "Adj Close", batch)
            if adj_piece.empty:
                adj_piece = close_piece
            all_close = _concat_field(all_close, close_piece)
            all_adj_close = _concat_field(all_adj_close, adj_piece)
            all_open = _concat_field(all_open, _field_frame(data, "Open", batch))
            all_high = _concat_field(all_high, _field_frame(data, "High", batch))
            all_low = _concat_field(all_low, _field_frame(data, "Low", batch))
            all_volume = _concat_field(all_volume, _field_frame(data, "Volume", batch))

        # Brief pause between download batches
        if batch_start + download_batch < len(yf_tickers):
            time.sleep(1)

    download_time = time.time() - t0
    price_frame = all_adj_close if not all_adj_close.empty else all_close
    downloaded_count = int(price_frame.notna().any().sum()) if not price_frame.empty else 0
    not_downloaded = total - downloaded_count
    log.info(
        f"Downloaded {downloaded_count}/{total} tickers in {download_time:.0f}s "
        f"({failed_batches} batch(es) dropped, {not_downloaded} tickers missing)"
    )

    # Analyse each stock from the downloaded data
    log.info("Analysing stocks...")
    results = {}
    filtered = 0
    errored = 0
    bar_frames: dict[str, pd.DataFrame] = {}

    momentum_close = all_adj_close if not all_adj_close.empty else all_close
    for col in momentum_close.columns:
        # col is like "PME.AX"
        ticker = col.replace(".AX", "") if isinstance(col, str) else str(col).replace(".AX", "")
        close_series = momentum_close[col].dropna()
        vol_series = all_volume[col].dropna() if col in all_volume.columns else None
        split_close = all_close[col].dropna() if col in all_close.columns else pd.Series(dtype="float64")

        if close_series.empty:
            empty_history += 1
            continue

        ohlcv = pd.DataFrame({
            "open": all_open[col] if col in all_open.columns else pd.NA,
            "high": all_high[col] if col in all_high.columns else pd.NA,
            "low": all_low[col] if col in all_low.columns else pd.NA,
            "close": all_close[col] if col in all_close.columns else split_close,
            "volume": all_volume[col] if col in all_volume.columns else pd.NA,
        })
        ohlcv = ohlcv.dropna(subset=["close"])
        if not ohlcv.empty:
            bar_frames[ticker] = ohlcv

        try:
            result = analyse_stock(ticker, close_series, vol_series)
            if result:
                meta = directory.get(ticker, {})
                result["an"] = meta.get("asx_name", "")
                result["gics"] = meta.get("gics", "")
                if not result.get("n") or result.get("n") == ticker:
                    if meta.get("asx_name"):
                        result["n"] = meta["asx_name"]
                if (not result.get("s") or result.get("s") == "Unknown") and meta.get("gics"):
                    # Keep Yahoo sector when present; GICS is a fallback label.
                    if meta["gics"] not in ("Not Applic", "Class Pend"):
                        result["s"] = meta["gics"]
                if not ohlcv.empty:
                    last = ohlcv.iloc[-1]
                    result["ld"] = pd.Timestamp(ohlcv.index[-1]).strftime("%Y-%m-%d")
                    result["o"] = None if pd.isna(last.get("open")) else round(float(last["open"]), 4)
                    result["h"] = None if pd.isna(last.get("high")) else round(float(last["high"]), 4)
                    result["l"] = None if pd.isna(last.get("low")) else round(float(last["low"]), 4)
                    result["c"] = None if pd.isna(last.get("close")) else round(float(last["close"]), 4)
                    result["v"] = None if pd.isna(last.get("volume")) else int(last["volume"])
                    result["px_basis"] = "yahoo_split_adjusted_no_dividend"
                dir_cap = meta.get("market_cap")
                if dir_cap:
                    result["mc"] = float(dir_cap)
                    result["mc_src"] = "asx_directory"
                    result["mc_asof"] = datetime.now(timezone.utc).date().isoformat()
                    result["mc_known"] = True
                results[ticker] = result
            else:
                filtered += 1
        except Exception as e:
            log.debug(f"Analysis failed for {ticker}: {e}")
            errored += 1

    if errored:
        log.warning(f"{errored} ticker(s) raised during analysis (excluded from results)")
    log.info(
        f"Analysis complete: {len(results)} passed, {filtered} filtered, "
        f"{errored} errored, {not_downloaded} not downloaded, {empty_history} empty histories"
    )

    # Fetch info (name, sector, market cap) only for stocks that passed
    info_stats = {
        "info_failures": 0,
        "info_incomplete": 0,
        "mcap_known": 0,
        "mcap_missing": 0,
        "mcap_carried_forward": 0,
        "yahoo_info_blocked": False,
    }
    fetch_info = os.environ.get("FETCH_INFO", "true").lower() == "true"
    if fetch_info and results:
        info_stats = fetch_info_batch(list(results.keys()), results, previous=previous)
    else:
        known = sum(1 for r in results.values() if r.get("mc"))
        info_stats["mcap_known"] = known
        info_stats["mcap_missing"] = len(results) - known

    elapsed = time.time() - t0
    log.info(f"Total scan time: {elapsed:.0f}s")

    result_list = list(results.values())
    result_list.sort(key=lambda x: (x["ts"], x["pp"], x.get("seg", {}).get("3mo", 0) or 0), reverse=True)

    stats = {
        "downloaded": downloaded_count,
        "not_downloaded": not_downloaded,
        "failed_batches": failed_batches,
        "analysis_errored": errored,
        "empty_history": empty_history,
        "info_failures": info_stats.get("info_failures", 0),
        "info_incomplete": info_stats.get("info_incomplete", 0),
        "mcap_known": info_stats.get("mcap_known", 0),
        "mcap_missing": info_stats.get("mcap_missing", 0),
        "mcap_carried_forward": info_stats.get("mcap_carried_forward", 0),
        "yahoo_info_blocked": info_stats.get("yahoo_info_blocked", False),
        "price_basis_momentum": "yahoo_dividend_and_split_adjusted",
        "price_basis_daily_bars": "yahoo_split_adjusted_no_dividend",
    }
    return result_list, stats, bar_frames


# ---------------------------------------------------------------------------
# Snapshot comparison
# ---------------------------------------------------------------------------

def load_previous(output_path: str) -> dict | None:
    try:
        with open(output_path) as f:
            prev = json.load(f)
        scan_ts = prev.get("ts")
        stocks = {}
        for s in prev.get("stocks", []):
            item = dict(s)
            item.setdefault("scan_ts", scan_ts)
            if not item.get("mc_asof") and scan_ts:
                item["mc_asof"] = str(scan_ts)[:10]
            stocks[s["t"]] = item
        return stocks
    except Exception:
        return None


def add_comparison(results: list[dict], prev: dict | None) -> list[dict]:
    if not prev:
        return results
    for stock in results:
        t = stock["t"]
        if t in prev:
            p = prev[t]
            stock["dpr"] = round((stock["pr"] - p["pr"]) / p["pr"], 4) if p.get("pr") else None
            stock["dts"] = stock["ts"] - p.get("ts", 0)
            pf = set(p.get("f", []))
            cf = set(stock.get("f", []))
            if "CU" in cf and "CU" not in pf:
                stock["f"].append("NU")
            if "CU" not in cf and "CU" in pf:
                stock["f"].append("LU")
    return results


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def build_output(results: list[dict], meta: dict) -> dict:
    flag_counts = {}
    for r in results:
        for f in r.get("f", []):
            flag_counts[f] = flag_counts.get(f, 0) + 1

    return {
        "ts": datetime.now().isoformat(),
        "meta": meta,
        "summary": {
            "scanned": meta["total"],
            "passed": len(results),
            "flags": flag_counts,
            "score_dist": {str(i): sum(1 for r in results if r["ts"] == i) for i in range(9)},
        },
        "stocks": results,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    tickers, directory = fetch_asx_directory()
    Path("asx_tickers_cache.json").write_text(json.dumps({"tickers": tickers, "directory": directory}))

    meta = {
        "total": len(tickers),
        "min_price": MIN_PRICE,
        "history": HISTORY_PERIOD,
        "start": datetime.now().isoformat(),
        "price_basis_momentum": "yahoo_dividend_and_split_adjusted",
        "price_basis_daily_bars": "yahoo_split_adjusted_no_dividend",
    }

    output_path = os.path.join(OUTPUT_DIR, "asx_momentum_data.json")

    prev = load_previous(output_path)

    results, scan_stats, bar_frames = run_scan(tickers, directory=directory, previous=prev)
    results = add_comparison(results, prev)

    meta["end"] = datetime.now().isoformat()
    meta["passed"] = len(results)
    meta["coverage"] = scan_stats
    if scan_stats.get("mcap_known", 0) == 0 and results:
        meta["market_cap_status"] = "unavailable"
        log.error("MARKET CAP DATA UNAVAILABLE for this scan")
    else:
        meta["market_cap_status"] = "ok"

    output = build_output(results, meta)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Custom encoder to handle numpy types and NaN
    class NumpySafeEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                if np.isnan(obj):
                    return None
                return float(obj)
            if isinstance(obj, (np.bool_,)):
                return bool(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return super().default(obj)

    # Also scrub any Python float NaN values before serialising
    def scrub_nans(obj):
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return None
        if isinstance(obj, dict):
            return {k: scrub_nans(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [scrub_nans(v) for v in obj]
        return obj

    output = scrub_nans(output)

    with open(output_path, "w") as f:
        json.dump(output, f, separators=(',', ':'), cls=NumpySafeEncoder)

    size_mb = os.path.getsize(output_path) / 1024 / 1024
    log.info(f"Written {output_path} ({size_mb:.1f} MB)")

    # Dated snapshot
    snapshot_dir = os.path.join(OUTPUT_DIR, "snapshots")
    os.makedirs(snapshot_dir, exist_ok=True)
    snap_name = f"snapshot_{datetime.now().strftime('%Y%m%d')}.json"
    with open(os.path.join(snapshot_dir, snap_name), "w") as f:
        json.dump(output, f, separators=(',', ':'), cls=NumpySafeEncoder)
    log.info(f"Snapshot: {snap_name}")

    bars_path = os.path.join(OUTPUT_DIR, "daily_bars.json.gz")
    write_daily_bars(bars_path, bar_frames)

    # Summary
    s = output["summary"]
    print(f"\n{'='*60}")
    print(f"  ASX MOMENTUM SCREENER — {datetime.now().strftime('%d %b %Y %H:%M')}")
    print(f"{'='*60}")
    print(f"  Scanned: {s['scanned']}  Passed: {s['passed']}")
    print(f"  Flags: {s['flags']}")
    if results:
        print(f"\n  Top 15 (segment returns — each band independently):")
        for r in results[:15]:
            seg = r.get("seg", {})
            ws = r.get("ws", {}).get("52", {})
            print(
                f"  {r['t']:<7} ${r['pr']:>7.2f}  scr={r['ts']}  "
                f"1w={seg.get('1wk',0) or 0:+.1%}  "
                f"1w→1m={seg.get('1mo',0) or 0:+.1%}  "
                f"1m→3m={seg.get('3mo',0) or 0:+.1%}  "
                f"3m→6m={seg.get('6mo',0) or 0:+.1%}  "
                f"6m→1y={seg.get('1yr',0) or 0:+.1%}  "
                f"wk_str={ws.get('cs',0):+d}  flags={','.join(r['f'])}"
            )
    print()


if __name__ == "__main__":
    main()