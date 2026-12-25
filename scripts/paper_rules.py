"""
Paper-trading eligibility, entry checks, ranking, and weekly log.

All price series used here must be split-adjusted and not dividend-adjusted.
Callers must pass only data up to and including the signal session.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

import pandas as pd

from paper_config import (
    FAILED_BREAKDOWN_PRIOR_WEEKS,
    MEDIAN_DOLLAR_VOLUME_SESSIONS,
    MIN_MARKET_CAP_AUD,
    MIN_MEDIAN_DOLLAR_VOLUME_AUD,
    MIN_PRICE_AUD,
    NEAR_HIGH_FRACTION,
    NEW_HIGH_LOOKBACK_SESSIONS,
    PULLBACK_MA_SESSIONS,
    PULLBACK_PRIOR_SESSIONS,
    RANK_DOLLAR_VOLUME_SESSIONS,
    SHORTLIST_MAX,
    SHORTLIST_MAX_PER_SECTOR,
)

UNKNOWN_SECTORS = {"", "unknown", "n/a", "na", "none", "not applic", "not applicable"}

ETF_QUOTE_TYPES = {"ETF", "MUTUALFUND", "INDEX", "MONEYMARKET"}

# Name fragments that mark a line as not an ordinary share / ordinary CDI.
_EXCLUDE_NAME_PATTERNS = [
    (re.compile(r"\bETFS?\b", re.I), "etf"),
    (re.compile(r"\bEXCHANGE TRADED\b", re.I), "etf"),
    (re.compile(r"\bPREFERENCE\b|\bPREFERRED\b|\bPREF\b", re.I), "preference"),
    (re.compile(r"\bHYBRID\b", re.I), "hybrid"),
    (re.compile(r"\bNOTES?\b", re.I), "note"),
    (re.compile(r"\bDEFERRED\b|\bDEF SET\b|\bDEFSETT\b", re.I), "deferred_settlement"),
    (re.compile(r"LISTED INVESTMENT", re.I), "listed_investment_vehicle"),
    (re.compile(r"INVESTMENT COMPANY", re.I), "listed_investment_vehicle"),
    (re.compile(r"INVESTMENT FUND", re.I), "listed_investment_vehicle"),
    (re.compile(r"INVESTMENT TRUST", re.I), "listed_investment_vehicle"),
    (re.compile(r"\bFUND LIMITED\b", re.I), "listed_investment_vehicle"),
    (re.compile(r"\bINCOME FUND\b", re.I), "listed_investment_vehicle"),
    (re.compile(r"LONG SHORT FUND", re.I), "listed_investment_vehicle"),
    (re.compile(r"OPPORTUNITIES FUND", re.I), "listed_investment_vehicle"),
    (re.compile(r"\bEQUITIES LIMITED\b", re.I), "listed_investment_vehicle"),
    (re.compile(r"\bSTRUCTURED\b", re.I), "structured_product"),
    (re.compile(r"TRUST IN RESPECT", re.I), "note"),
    (re.compile(r"MORTGAGE FUNDING", re.I), "note"),
    (re.compile(r"LOAN NOTE", re.I), "note"),
]


def _clean_text(value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def sector_bucket(sector: str | None) -> str:
    text = _clean_text(sector)
    if text.lower() in UNKNOWN_SECTORS:
        return "Unknown"
    return text


def classify_security(
    code: str,
    *,
    yahoo_name: str | None = None,
    long_name: str | None = None,
    quote_type: str | None = None,
    asx_name: str | None = None,
    gics: str | None = None,
) -> tuple[bool, str | None]:
    """Return (is_ordinary_or_ordinary_cdi, exclusion_reason)."""
    qt = _clean_text(quote_type).upper()
    if qt in ETF_QUOTE_TYPES:
        return False, "etf"
    if qt and qt not in {"EQUITY", "NONE"}:
        return False, "not_ordinary"

    names = " ".join(
        part for part in (_clean_text(yahoo_name), _clean_text(long_name), _clean_text(asx_name)) if part
    )
    gics_text = _clean_text(gics)

    for pattern, reason in _EXCLUDE_NAME_PATTERNS:
        if names and pattern.search(names):
            return False, reason

    asx = _clean_text(asx_name).upper()
    # WAM-family listed investment companies.
    if asx.startswith("WAM ") and asx.endswith("LIMITED"):
        return False, "listed_investment_vehicle"
    # LIC names such as "ARGO INVESTMENTS LIMITED" with no operating GICS.
    if (
        gics_text.lower() in {"not applic", "not applicable", ""}
        and re.search(r"\bINVESTMENTS LIMITED\b", asx)
    ):
        return False, "listed_investment_vehicle"
    if gics_text.lower() in {"not applic", "not applicable"} and re.search(
        r"\b(FUND|TRUST)\b", asx
    ) and not re.search(r"\b(LIMITED|LTD)\b", asx):
        # Unlisted-style trusts quoted on ASX (ABS, private funds). Keep
        # operating companies whose legal name includes Limited/Ltd.
        if re.search(r"\b(TRUST|FUND)\b", asx):
            return False, "listed_investment_vehicle"

    return True, None


def _as_series(values) -> pd.Series:
    if isinstance(values, pd.Series):
        series = values.copy()
    else:
        series = pd.Series(list(values), dtype="float64")
    return pd.to_numeric(series, errors="coerce")


def aligned_ohlcv(
    close: pd.Series,
    high: pd.Series | None = None,
    low: pd.Series | None = None,
    open_: pd.Series | None = None,
    volume: pd.Series | None = None,
) -> pd.DataFrame:
    frame = pd.DataFrame({"close": _as_series(close)})
    if high is not None:
        frame["high"] = _as_series(high)
    if low is not None:
        frame["low"] = _as_series(low)
    if open_ is not None:
        frame["open"] = _as_series(open_)
    if volume is not None:
        frame["volume"] = _as_series(volume)
    frame = frame.dropna(subset=["close"])
    frame = frame[frame["close"] > 0]
    return frame.sort_index()


def median_dollar_volume(close: pd.Series, volume: pd.Series, sessions: int = MEDIAN_DOLLAR_VOLUME_SESSIONS) -> float | None:
    frame = pd.DataFrame({"close": _as_series(close), "volume": _as_series(volume)}).dropna()
    if len(frame) < sessions:
        return None
    tail = frame.tail(sessions)
    dollar = tail["close"] * tail["volume"]
    if dollar.isna().any():
        return None
    return float(dollar.median())


def avg_dollar_volume(close: pd.Series, volume: pd.Series, sessions: int = RANK_DOLLAR_VOLUME_SESSIONS) -> float | None:
    frame = pd.DataFrame({"close": _as_series(close), "volume": _as_series(volume)}).dropna()
    if len(frame) < sessions:
        return None
    tail = frame.tail(sessions)
    return float((tail["close"] * tail["volume"]).mean())


def latest_session_date(last_dates: Iterable) -> pd.Timestamp | None:
    dates = [pd.Timestamp(d).normalize() for d in last_dates if d is not None and not pd.isna(d)]
    if not dates:
        return None
    counts = Counter(dates)
    # Mode is the latest ASX session; a lone bad future stamp cannot win.
    return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]


def new_high_signal(close: pd.Series, lookback: int = NEW_HIGH_LOOKBACK_SESSIONS) -> bool | None:
    """True if latest close is at or above the highest close of the last `lookback` sessions.

    Returns None when history is shorter than `lookback`.
    """
    series = _as_series(close).dropna()
    if len(series) < lookback:
        return None
    window = series.tail(lookback)
    latest = float(window.iloc[-1])
    highest = float(window.max())
    return latest >= highest


def pullback_signal(
    close: pd.Series,
    low: pd.Series,
    ma_sessions: int = PULLBACK_MA_SESSIONS,
    prior_sessions: int = PULLBACK_PRIOR_SESSIONS,
) -> bool | None:
    """First pullback to the 20-day average of closes.

    On each of the previous `prior_sessions` sessions the daily low was above
    that day's moving average, and on the latest session the low is at or
    below its moving average.

    Needs ma_sessions + prior_sessions bars (40 when both are 20).
    Returns None when history is insufficient or lows are missing.
    """
    frame = pd.DataFrame({"close": _as_series(close), "low": _as_series(low)}).dropna()
    needed = ma_sessions + prior_sessions
    if len(frame) < needed:
        return None
    sma = frame["close"].rolling(ma_sessions, min_periods=ma_sessions).mean()
    # Previous `prior_sessions` rows, excluding the latest.
    prior = frame.index[-(prior_sessions + 1):-1]
    latest = frame.index[-1]
    if sma.loc[prior].isna().any() or pd.isna(sma.loc[latest]):
        return None
    prior_lows_above = bool((frame.loc[prior, "low"] > sma.loc[prior]).all())
    latest_low_touches = bool(frame.loc[latest, "low"] <= sma.loc[latest])
    return prior_lows_above and latest_low_touches


def near_252_high(close: pd.Series, lookback: int = NEW_HIGH_LOOKBACK_SESSIONS, fraction: float = NEAR_HIGH_FRACTION) -> bool | None:
    series = _as_series(close).dropna()
    if len(series) < lookback:
        return None
    window = series.tail(lookback)
    highest = float(window.max())
    if highest <= 0:
        return None
    latest = float(window.iloc[-1])
    return latest >= highest * (1.0 - fraction)


def eligibility_reason(
    *,
    is_ordinary: bool,
    ordinary_reason: str | None,
    market_cap: float | None,
    market_cap_known: bool,
    median_dollar_vol: float | None,
    price: float | None,
    last_trade_date,
    latest_session,
    min_market_cap: float = MIN_MARKET_CAP_AUD,
    min_median_dollar_vol: float = MIN_MEDIAN_DOLLAR_VOLUME_AUD,
    min_price: float = MIN_PRICE_AUD,
) -> str | None:
    """Return the first failing eligibility reason, or None if eligible."""
    if not is_ordinary:
        return ordinary_reason or "not_ordinary"
    if price is None or not math.isfinite(price) or price < min_price:
        return "price_below_min"
    if last_trade_date is None or latest_session is None:
        return "stale_or_suspended"
    if pd.Timestamp(last_trade_date).normalize() != pd.Timestamp(latest_session).normalize():
        return "stale_or_suspended"
    if median_dollar_vol is None:
        return "insufficient_history_for_liquidity"
    if median_dollar_vol < min_median_dollar_vol:
        return "median_value_below_min"
    if not market_cap_known or market_cap is None or market_cap <= 0:
        return "unknown_market_cap"
    if market_cap < min_market_cap:
        return "market_cap_below_min"
    return None


def rank_shortlist(
    rows: list[dict],
    *,
    max_names: int = SHORTLIST_MAX,
    max_per_sector: int = SHORTLIST_MAX_PER_SECTOR,
) -> list[dict]:
    """Rank signal rows by 20-day average dollar volume, apply sector cap."""
    ordered = sorted(
        rows,
        key=lambda r: (
            -(r.get("adv20") or 0.0),
            r.get("code") or "",
        ),
    )
    picked: list[dict] = []
    sector_counts: dict[str, int] = {}
    for row in ordered:
        if len(picked) >= max_names:
            break
        bucket = sector_bucket(row.get("sector"))
        if sector_counts.get(bucket, 0) >= max_per_sector:
            continue
        sector_counts[bucket] = sector_counts.get(bucket, 0) + 1
        picked.append(row)
    return picked


def weekly_failed_breakdowns(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    prior_weeks: int = FAILED_BREAKDOWN_PRIOR_WEEKS,
) -> dict | None:
    """Log-only weekly failed breakdown on completed weeks.

    The completed week's low is below the lowest low of the prior
    `prior_weeks` completed weeks, and that week's close is back above
    that level. Returns None when history is insufficient. The current
    incomplete week is ignored.
    """
    frame = pd.DataFrame({
        "high": _as_series(high),
        "low": _as_series(low),
        "close": _as_series(close),
    }).dropna()
    if frame.empty:
        return None
    if not isinstance(frame.index, pd.DatetimeIndex):
        return None

    weekly = pd.DataFrame({
        "high": frame["high"].resample("W-FRI").max(),
        "low": frame["low"].resample("W-FRI").min(),
        "close": frame["close"].resample("W-FRI").last(),
        "last_session": frame["close"].resample("W-FRI").apply(lambda s: s.index.max() if len(s) else pd.NaT),
    }).dropna(subset=["high", "low", "close"])

    if weekly.empty:
        return None

    latest_session = pd.Timestamp(frame.index.max()).normalize()
    last_week_end = pd.Timestamp(weekly.index.max()).normalize()
    # Drop the current week until its Friday session is in the data.
    if latest_session < last_week_end:
        weekly = weekly.iloc[:-1]
    if len(weekly) < prior_weeks + 1:
        return None

    completed = weekly.iloc[-1]
    prior = weekly.iloc[-(prior_weeks + 1):-1]
    prior_low = float(prior["low"].min())
    week_low = float(completed["low"])
    week_close = float(completed["close"])
    triggered = week_low < prior_low and week_close > prior_low
    return {
        "triggered": triggered,
        "week_ending": pd.Timestamp(weekly.index.max()).strftime("%Y-%m-%d"),
        "week_low": week_low,
        "week_close": week_close,
        "prior_low": prior_low,
    }


def count_reasons(reasons: Iterable[str | None]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for reason in reasons:
        key = reason or "eligible"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
