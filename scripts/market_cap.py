"""Market-cap lookup helpers.

Yahoo `.info` often returns a stub dict (truthy, but with no marketCap or
name). The old scanner treated that as success and stored 0, which then
passed the digest market-cap test. These helpers treat incomplete payloads
as failures and never invent a value.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone


def _finite_positive(value) -> float | None:
    try:
        if value is None:
            return None
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number <= 0:
        return None
    return number


def info_payload_is_usable(info: dict | None) -> bool:
    """A payload is usable if it identifies the security or carries a size."""
    if not info or not isinstance(info, dict):
        return False
    if _finite_positive(info.get("marketCap")):
        return True
    if _finite_positive(info.get("sharesOutstanding")):
        return True
    for key in ("shortName", "longName", "quoteType", "symbol"):
        value = info.get(key)
        if isinstance(value, str) and value.strip():
            return True
    return False


def market_cap_from_info(info: dict | None, last_price: float | None = None) -> tuple[float | None, str | None]:
    """Return (market_cap, source) from a Yahoo info payload.

    Source is 'yahoo_market_cap' or 'yahoo_shares_x_price'. Missing stays missing.
    """
    if not info:
        return None, None
    direct = _finite_positive(info.get("marketCap"))
    if direct is not None:
        return direct, "yahoo_market_cap"
    shares = _finite_positive(info.get("sharesOutstanding"))
    price = _finite_positive(last_price) or _finite_positive(info.get("currentPrice")) or _finite_positive(
        info.get("regularMarketPrice")
    )
    if shares is not None and price is not None:
        return shares * price, "yahoo_shares_x_price"
    return None, None


def parse_asof(value) -> datetime | None:
    if not value:
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            try:
                dt = datetime.strptime(text[:10], "%Y-%m-%d")
            except ValueError:
                return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def carry_forward_market_cap(
    previous: dict | None,
    *,
    asof_now: datetime,
    max_age_days: int,
) -> tuple[float | None, str | None, str | None]:
    """Reuse a recent known market cap from the previous scan.

    Returns (market_cap, asof_date, source_label) or (None, None, None).
    """
    if not previous:
        return None, None, None
    cap = _finite_positive(previous.get("mc"))
    if cap is None:
        return None, None, None
    asof = previous.get("mc_asof") or previous.get("scan_ts")
    asof_dt = parse_asof(asof)
    if asof_dt is None:
        return None, None, None
    if asof_now.tzinfo is None:
        asof_now = asof_now.replace(tzinfo=timezone.utc)
    if asof_now - asof_dt > timedelta(days=max_age_days):
        return None, None, None
    asof_date = asof_dt.date().isoformat()
    return cap, asof_date, "carried_forward"


def market_caps_unavailable(known: int, scanned: int, min_ratio: float) -> bool:
    if scanned <= 0:
        return True
    if known <= 0:
        return True
    return (known / scanned) < min_ratio
