"""
Paper-trading selection thresholds.

These values are the owner's approved judgement settings. Do not tune them
here without a new approval. Track 1 / Track 2 digest filters stay in
momentum_digest.py and are separate from this paper shortlist.
"""

# Eligibility
MIN_MARKET_CAP_AUD = 300_000_000
MIN_MEDIAN_DOLLAR_VOLUME_AUD = 1_000_000
MEDIAN_DOLLAR_VOLUME_SESSIONS = 60
MIN_PRICE_AUD = 0.50

# Entry checks
NEW_HIGH_LOOKBACK_SESSIONS = 252
PULLBACK_MA_SESSIONS = 20
PULLBACK_PRIOR_SESSIONS = 20

# Daily shortlist
SHORTLIST_MAX = 20
SHORTLIST_MAX_PER_SECTOR = 5
RANK_DOLLAR_VOLUME_SESSIONS = 20
NEAR_HIGH_FRACTION = 0.05  # within 5% of 252-day closing high

# Weekly failed-breakdown log (log only, never shortlisted)
FAILED_BREAKDOWN_PRIOR_WEEKS = 20

# Daily bars kept on disk (covers 252-session high and 20+20 week log)
BARS_SESSIONS_TO_KEEP = 280

# Market-cap reuse: a labelled carry-forward may be used only if it is recent
CARRY_FORWARD_MAX_AGE_DAYS = 7

# If fewer than this share of scanned names have a known market cap, treat
# market caps as unavailable for the paper shortlist.
MARKET_CAP_UNAVAILABLE_KNOWN_RATIO = 0.05
