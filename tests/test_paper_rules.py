"""Made-up price series covering eligibility, entries, ranking, and sector cap."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from market_cap import (  # noqa: E402
    carry_forward_market_cap,
    info_payload_is_usable,
    market_cap_from_info,
    market_caps_unavailable,
)
from paper_config import (  # noqa: E402
    MIN_MARKET_CAP_AUD,
    MIN_MEDIAN_DOLLAR_VOLUME_AUD,
    MIN_PRICE_AUD,
    SHORTLIST_MAX,
    SHORTLIST_MAX_PER_SECTOR,
)
from paper_rules import (  # noqa: E402
    classify_security,
    eligibility_reason,
    median_dollar_volume,
    new_high_signal,
    pullback_signal,
    rank_shortlist,
    sector_bucket,
)
from paper_shortlist import build_paper_shortlist  # noqa: E402
from scan import _directory_from_frame, is_listed_asx_code  # noqa: E402


def _dates(n: int, start: str = "2024-01-02") -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n)


def _series(values, start: str = "2024-01-02") -> pd.Series:
    idx = _dates(len(values), start)
    return pd.Series(values, index=idx, dtype="float64")


def _eligible_kwargs(**overrides):
    base = dict(
        is_ordinary=True,
        ordinary_reason=None,
        market_cap=MIN_MARKET_CAP_AUD,
        market_cap_known=True,
        median_dollar_vol=MIN_MEDIAN_DOLLAR_VOLUME_AUD,
        price=MIN_PRICE_AUD,
        last_trade_date="2026-12-24",
        latest_session="2026-12-24",
    )
    base.update(overrides)
    return base


class TestAsxCodes:
    def test_digit_codes_are_kept(self):
        assert is_listed_asx_code("A2M")
        assert is_listed_asx_code("360")
        assert is_listed_asx_code("CBA")
        assert not is_listed_asx_code("")
        assert not is_listed_asx_code("TOOLONG")
        assert not is_listed_asx_code("A2M.AX")

    def test_directory_keeps_a2m_and_360(self):
        df = pd.DataFrame(
            {
                "ASX code": ["A2M", "360", "CBA", "A2M.AX"],
                "Company name": ["THE A2 MILK COMPANY LIMITED", "LIFE360 INC.", "COMMONWEALTH BANK", "bad"],
                "GICS industry group": ["Food", "Software", "Banks", ""],
            }
        )
        tickers, directory = _directory_from_frame(df)
        assert tickers == ["A2M", "360", "CBA"]
        assert "A2M" in directory and "360" in directory


class TestClassify:
    def test_ordinary_share_and_cdi_pass(self):
        ok, reason = classify_security("CPU", yahoo_name="CSHARE FPO [CPU]", quote_type="EQUITY")
        assert ok and reason is None
        ok, reason = classify_security(
            "AVH", yahoo_name="AVITA MED CDI 5:1 [AVH]", quote_type="EQUITY", asx_name="AVITA MEDICAL INC."
        )
        assert ok and reason is None

    def test_etf_excluded(self):
        ok, reason = classify_security("STW", yahoo_name="SPDR 200 ETF UNITS [STW]", quote_type="ETF")
        assert not ok and reason == "etf"

    def test_listed_fund_excluded_but_operating_investments_kept(self):
        ok, reason = classify_security(
            "LSF", asx_name="L1 LONG SHORT FUND LIMITED", gics="Not Applic", quote_type="EQUITY"
        )
        assert not ok and reason == "listed_investment_vehicle"
        ok, reason = classify_security(
            "PMV", asx_name="PREMIER INVESTMENTS LIMITED", gics="Consumer Discretionary Distribution & Retail", quote_type="EQUITY"
        )
        assert ok and reason is None

    def test_lic_excluded(self):
        ok, reason = classify_security(
            "AFI",
            yahoo_name="AUS.FOUND. FPO [AFI]",
            long_name="Australian Foundation Investment Company Limited",
            quote_type="EQUITY",
            asx_name="AUSTRALIAN FOUNDATION INVESTMENT COMPANY LIMITED",
            gics="Not Applic",
        )
        assert not ok and reason == "listed_investment_vehicle"

    def test_preference_note_hybrid_deferred_excluded(self):
        assert classify_security("NABPA", yahoo_name="NAB PREFERENCE", quote_type="EQUITY")[1] == "preference"
        assert classify_security("LCN", asx_name="LATITUDE AUSTRALIA CREDIT CARD LOAN NOTE TRUST")[1] == "note"
        assert classify_security("XYZ", yahoo_name="BANK HYBRID")[1] == "hybrid"
        assert classify_security("ABC", yahoo_name="ABC DEFERRED SETTLEMENT")[1] == "deferred_settlement"


class TestEligibility:
    def test_all_rules_pass_at_boundaries(self):
        assert eligibility_reason(**_eligible_kwargs()) is None

    def test_price_below_min(self):
        assert eligibility_reason(**_eligible_kwargs(price=0.49)) == "price_below_min"
        assert eligibility_reason(**_eligible_kwargs(price=0.50)) is None

    def test_blank_market_cap_is_not_eligible(self):
        assert eligibility_reason(**_eligible_kwargs(market_cap=None, market_cap_known=False)) == "unknown_market_cap"
        assert eligibility_reason(**_eligible_kwargs(market_cap=0, market_cap_known=False)) == "unknown_market_cap"

    def test_market_cap_below_min(self):
        assert eligibility_reason(**_eligible_kwargs(market_cap=MIN_MARKET_CAP_AUD - 1)) == "market_cap_below_min"
        assert eligibility_reason(**_eligible_kwargs(market_cap=MIN_MARKET_CAP_AUD)) is None

    def test_median_value_and_insufficient_history(self):
        assert eligibility_reason(**_eligible_kwargs(median_dollar_vol=None)) == "insufficient_history_for_liquidity"
        assert eligibility_reason(**_eligible_kwargs(median_dollar_vol=MIN_MEDIAN_DOLLAR_VOLUME_AUD - 1)) == "median_value_below_min"
        close = _series([10.0] * 60)
        volume = _series([100_000] * 60)  # $1.0M exactly
        assert median_dollar_volume(close, volume) == pytest.approx(1_000_000)
        volume_low = _series([99_999] * 60)
        assert median_dollar_volume(close, volume_low) < MIN_MEDIAN_DOLLAR_VOLUME_AUD
        short_close = _series([10.0] * 59)
        short_vol = _series([200_000] * 59)
        assert median_dollar_volume(short_close, short_vol) is None

    def test_stale_or_suspended(self):
        assert eligibility_reason(**_eligible_kwargs(last_trade_date="2026-12-23")) == "stale_or_suspended"
        assert eligibility_reason(**_eligible_kwargs(last_trade_date=None)) == "stale_or_suspended"

    def test_not_ordinary(self):
        assert eligibility_reason(**_eligible_kwargs(is_ordinary=False, ordinary_reason="etf")) == "etf"


class TestNewHigh:
    def test_insufficient_history(self):
        close = _series([1.0] * 251)
        assert new_high_signal(close) is None

    def test_boundary_equal_to_prior_high(self):
        values = [10.0] * 251 + [10.0]
        assert new_high_signal(_series(values)) is True

    def test_boundary_just_below_high(self):
        values = [10.0] * 250 + [12.0] + [11.999]
        assert new_high_signal(_series(values)) is False

    def test_new_high_above(self):
        values = [10.0] * 251 + [10.01]
        assert new_high_signal(_series(values)) is True

    def test_does_not_use_data_after_signal_session(self):
        values = [10.0] * 251 + [10.5]
        close = _series(values)
        # A later spike must not affect the check when the caller slices to the signal session.
        later = pd.concat([close, pd.Series([99.0], index=_dates(1, start=close.index[-1] + pd.Timedelta(days=1)))])
        assert new_high_signal(later.iloc[:-1]) is True
        assert new_high_signal(close) is True


class TestPullback:
    def _flat_then_touch(self, n=40, close=10.0, prior_low=10.2, latest_low=10.0):
        closes = [close] * n
        lows = [prior_low] * (n - 1) + [latest_low]
        return _series(closes), _series(lows)

    def test_insufficient_history(self):
        close, low = self._flat_then_touch(n=39)
        assert pullback_signal(close, low) is None

    def test_boundary_low_equal_to_average_triggers(self):
        close, low = self._flat_then_touch(latest_low=10.0)
        # SMA is 10.0; latest low at the average must trigger.
        assert pullback_signal(close, low) is True

    def test_boundary_low_above_average_does_not_trigger(self):
        close, low = self._flat_then_touch(latest_low=10.0001)
        assert pullback_signal(close, low) is False

    def test_prior_low_equal_to_average_is_not_above(self):
        closes = [10.0] * 40
        lows = [10.2] * 39 + [9.9]
        lows[19] = 10.0  # first of the previous 20 sessions (index 19 if n=40? )
        # previous 20 sessions are indices 19..38 when latest is 39
        close = _series(closes)
        low = _series(lows)
        # Set every prior low well above, then one prior low equal to SMA.
        low.iloc[-21:-1] = 10.2
        low.iloc[-5] = 10.0  # equal, not above
        low.iloc[-1] = 9.9
        assert pullback_signal(close, low) is False

    def test_prior_session_must_have_stayed_above(self):
        close, low = self._flat_then_touch()
        low.iloc[-2] = 9.5  # yesterday already touched
        assert pullback_signal(close, low) is False


class TestRankingAndSectorCap:
    def test_ranks_by_adv_and_caps_sector_and_unknown(self):
        rows = []
        # 6 unknown-sector names with descending ADV
        for i, adv in enumerate([90, 80, 70, 60, 50, 40]):
            rows.append({"code": f"U{i}", "sector": "Unknown", "adv20": adv})
        rows.append({"code": "M1", "sector": "Materials", "adv20": 100})
        rows.append({"code": "M2", "sector": "Materials", "adv20": 95})
        # blank sector counts as Unknown
        rows.append({"code": "Ublank", "sector": "", "adv20": 85})
        picked = rank_shortlist(rows, max_names=SHORTLIST_MAX, max_per_sector=SHORTLIST_MAX_PER_SECTOR)
        codes = [r["code"] for r in picked]
        assert codes[0] == "M1"
        unknown = [r for r in picked if sector_bucket(r["sector"]) == "Unknown"]
        assert len(unknown) == 5
        assert "U5" not in codes  # 6th unknown dropped by sector cap
        materials = [r for r in picked if r["sector"] == "Materials"]
        assert len(materials) == 2

    def test_shortlist_max_20(self):
        rows = [{"code": f"S{i:02d}", "sector": f"Sec{i}", "adv20": 1000 - i} for i in range(25)]
        picked = rank_shortlist(rows)
        assert len(picked) == 20
        assert [r["code"] for r in picked] == [f"S{i:02d}" for i in range(20)]


class TestMarketCapHelpers:
    def test_stub_info_is_not_usable(self):
        assert info_payload_is_usable({}) is False
        assert info_payload_is_usable({"trailingPegRatio": None}) is False
        assert info_payload_is_usable({"shortName": "BHP GROUP FPO [BHP]"}) is True

    def test_blank_market_cap_stays_blank(self):
        cap, source = market_cap_from_info({"shortName": "STW", "marketCap": None})
        assert cap is None and source is None

    def test_shares_times_price_fallback(self):
        cap, source = market_cap_from_info({"sharesOutstanding": 1_000_000}, last_price=2.5)
        assert cap == 2_500_000
        assert source == "yahoo_shares_x_price"

    def test_carry_forward_labels_date(self):
        from datetime import datetime, timezone
        cap, asof, source = carry_forward_market_cap(
            {"mc": 500_000_000, "mc_asof": "2026-12-23"},
            asof_now=datetime(2026, 12, 24, tzinfo=timezone.utc),
            max_age_days=7,
        )
        assert cap == 500_000_000
        assert asof == "2026-12-23"
        assert source == "carried_forward"

    def test_unavailable_when_none_known(self):
        assert market_caps_unavailable(0, 900, 0.05) is True
        assert market_caps_unavailable(800, 900, 0.05) is False


def _bars_payload(ticker_frames: dict[str, pd.DataFrame]) -> dict:
    dates = sorted({pd.Timestamp(d).strftime("%Y-%m-%d") for frame in ticker_frames.values() for d in frame.index})
    tickers = {}
    for ticker, frame in ticker_frames.items():
        by_date = {pd.Timestamp(idx).strftime("%Y-%m-%d"): row for idx, row in frame.iterrows()}
        tickers[ticker] = {
            "o": [None if d not in by_date else float(by_date[d]["open"]) for d in dates],
            "h": [None if d not in by_date else float(by_date[d]["high"]) for d in dates],
            "l": [None if d not in by_date else float(by_date[d]["low"]) for d in dates],
            "c": [None if d not in by_date else float(by_date[d]["close"]) for d in dates],
            "v": [None if d not in by_date else int(by_date[d]["volume"]) for d in dates],
        }
    return {"basis": "yahoo_split_adjusted_no_dividend", "dates": dates, "tickers": tickers}


def _ohlcv_frame(closes, lows=None, volume=200_000):
    n = len(closes)
    idx = _dates(n)
    lows = lows if lows is not None else [c * 0.99 for c in closes]
    return pd.DataFrame(
        {
            "open": closes,
            "high": [c * 1.01 for c in closes],
            "low": lows,
            "close": closes,
            "volume": [volume] * n,
        },
        index=idx,
    )


class TestShortlistIntegration:
    def test_blank_market_cap_scan_is_announced(self):
        closes = [10.0] * 252
        frame = _ohlcv_frame(closes)
        scan = {
            "ts": "2026-12-24T00:00:00",
            "stocks": [
                {"t": "AAA", "n": "AAA FPO", "s": "Materials", "mc": 0, "pr": 10.0, "f": [], "ts": 1, "v20": 200000},
            ],
        }
        paper = build_paper_shortlist(scan, _bars_payload({"AAA": frame}), fetch_earnings=False)
        assert paper["market_cap_status"] == "unavailable"
        assert paper["shortlist"] == []
        assert any("MARKET CAP DATA UNAVAILABLE" in note for note in paper["notes"])

    def test_stale_share_excluded_and_counted(self):
        live = _ohlcv_frame([10.0] * 252)
        stale = _ohlcv_frame([10.0] * 252)
        stale.index = _dates(252, start="2023-01-02")
        scan = {
            "ts": "2026-12-24T00:00:00",
            "stocks": [
                {"t": "LIVE", "n": "LIVE FPO", "s": "Materials", "mc": 500_000_000, "pr": 10, "f": [], "ts": 1, "v20": 1},
                {"t": "OLD", "n": "OLD FPO", "s": "Materials", "mc": 500_000_000, "pr": 10, "f": [], "ts": 1, "v20": 1},
            ],
        }
        paper = build_paper_shortlist(scan, _bars_payload({"LIVE": live, "OLD": stale}), fetch_earnings=False)
        assert paper["exclusion_counts"].get("stale_or_suspended", 0) >= 1
        assert paper["eligible_count"] == 1

    def test_zero_volume_latest_session_is_stale(self):
        live = _ohlcv_frame([10.0] * 252)
        halted = _ohlcv_frame([10.0] * 252)
        halted.iloc[-1, halted.columns.get_loc("volume")] = 0
        scan = {
            "ts": "2026-12-24T00:00:00",
            "stocks": [
                {"t": "LIVE", "n": "LIVE FPO", "s": "Materials", "mc": 500_000_000, "pr": 10, "f": [], "ts": 1, "v20": 1},
                {"t": "HALT", "n": "HALT FPO", "s": "Materials", "mc": 500_000_000, "pr": 10, "f": [], "ts": 1, "v20": 1},
            ],
        }
        paper = build_paper_shortlist(scan, _bars_payload({"LIVE": live, "HALT": halted}), fetch_earnings=False)
        assert paper["exclusion_counts"].get("stale_or_suspended", 0) >= 1
        assert paper["eligible_count"] == 1
