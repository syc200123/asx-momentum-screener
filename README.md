# ASX Momentum Screener

Automated daily momentum screening of all ASX-listed stocks. Scans ~2,000 stocks overnight via GitHub Actions, publishes results to GitHub Pages. Open the page and the top-scoring stocks are ready.

**Live site:** `https://<your-username>.github.io/asx-momentum-screener/`

## Architecture

```
GitHub Actions (weekdays 6:00 AM AEST)
  └─→ Python scans all ASX stocks (5yr history via Yahoo Finance)
      └─→ Computes momentum scores, streaks, win rates
          └─→ Commits JSON to docs/data/
              └─→ GitHub Pages serves React frontend + data
                  └─→ Open page → results are already loaded
```

## Setup (5 minutes)

### 1. Create the repository

```bash
git clone <this-repo> asx-momentum-screener
cd asx-momentum-screener
git remote set-url origin https://github.com/<your-username>/asx-momentum-screener.git
git push -u origin main
```

### 2. Enable GitHub Pages

1. Go to **Settings → Pages**
2. Source: **Deploy from a branch**
3. Branch: **main**, folder: **/docs**
4. Save

### 3. Run the first scan

Either wait for the next scheduled run (weekdays 6:00 AM AEST), or trigger manually:

1. Go to **Actions → ASX Momentum Scan**
2. Click **Run workflow**

The scan takes roughly 15–30 minutes. Once complete, it commits the JSON data and your site is live.

### 4. Open the site

Navigate to `https://<your-username>.github.io/asx-momentum-screener/`

Results load automatically. No clicks needed.

## Paper-trading shortlist

The digest now includes a **paper-trading shortlist**. It is not a buy signal. Chart read, news and earnings checks stay manual.

Eligible shares must be ordinary shares or ordinary CDIs, with known market cap ≥ A$300M, 60-session median daily value ≥ A$1M, price ≥ A$0.50, and a last trade on the latest ASX session. Every eligible share is then checked for a 252-day closing high and a first pullback to the 20-day average. Signals are ranked by 20-day average dollar volume, up to 20 names and 5 per sector.

Entry checks use Yahoo prices that are split-adjusted and **not** dividend-adjusted. Track 1 / Track 2 momentum scores still use dividend-and-split-adjusted closes, so past scores stay comparable. Daily high, low, open, close and volume are stored in `docs/data/daily_bars.json.gz` (rolling, last 280 sessions) rather than inside each dated snapshot, because snapshots are already large and are committed to the repo.

Market cap is taken first from the public ASX directory file. Yahoo `.info` is only a fallback, because that endpoint often returns a stub or an invalid-crumb error and used to store `0`. A blank market cap is not eligible. If a recent earlier value is reused, the snapshot stores its date and labels it `carried_forward`. If market caps are unavailable for a scan, the paper shortlist says so and does not emit an unfiltered list.

Track 2 remains in the digest as **information only**. Thresholds live in `scripts/paper_config.py`.

## Screening Logic

### Momentum Score (0–8)

The score is built from **segment** returns, not cumulative returns. The eight segments are separate time bands (for example, "1mo" is the move from 1 week ago to 1 month ago). A stock earns a point for a segment when that segment's return is **above 0**. The 0.2% daily figure is not used by the code.

### Streak Analysis

The frontend lets you dynamically choose:

- **Granularity**: Weekly (W), Monthly (M), or Quarterly (Q)
- **Lookback window**: e.g., 52 weeks, 36 months, 20 quarters

For each combination, the app shows:
- **Current streak**: consecutive positive periods ending now (+12 = 12 straight positive weeks)
- **Best streak**: longest positive run in the lookback window
- **Worst streak**: longest negative run
- **Win rate**: percentage of positive periods
- **Avg win / Avg loss**: mean return for positive vs negative periods

Click any row to expand and see a visual heatmap of individual period returns.

### Flags

| Flag | Code | Meaning |
|------|------|---------|
| ↑ Uptrend | CU | Positive segment returns across 1wk, 1mo, 3mo, 6mo, 1yr |
| ↑↑ Extended | EU | Uptrend + positive at 2yr and 3yr |
| ⚡ Accel | AC | Each shorter period has higher daily avg than the next longer |
| 🔥 Hot | HS | 8+ consecutive positive weeks |
| ❄ Cold | CS | 6+ consecutive negative weeks |
| ✓ Consistent | CW | 70%+ weekly win rate over 52 weeks |
| ★ New | NU | Entered uptrend since previous scan |
| ↓ Lost | LU | Broke uptrend since previous scan |

### Size Optimisation

Full granular data (every weekly/monthly/quarterly return) is included only for stocks scoring 3+ or flagged as uptrend. All others get summary statistics only. This keeps the JSON under ~5MB for fast page loads.

## File Structure

```
asx-momentum-screener/
├── .github/workflows/scan.yml    # GitHub Actions workflow
├── scripts/scan.py               # Python scanner
├── scripts/paper_config.py       # Paper-trading thresholds (do not tune)
├── scripts/paper_rules.py        # Eligibility, entry checks, ranking
├── scripts/paper_shortlist.py    # Daily paper shortlist builder
├── scripts/momentum_digest.py    # Track 1 / Track 2 digest + paper section
├── tests/                        # Unit tests with made-up price series
├── docs/                         # GitHub Pages root
│   ├── index.html                # Self-contained React frontend
│   └── data/
│       ├── asx_momentum_data.json  # Latest scan results
│       ├── daily_bars.json.gz      # Rolling split-adjusted OHLCV (paper checks)
│       ├── paper_shortlist.json    # Machine-readable paper shortlist
│       └── snapshots/              # Dated snapshots for comparison
└── README.md
```

## Running Locally

```bash
# Install dependencies
pip install yfinance requests pandas numpy

# Run scan (outputs to docs/data/)
python scripts/scan.py
python scripts/momentum_digest.py
python -m pytest tests -q

# Serve locally
cd docs && python -m http.server 8000
# Open http://localhost:8000
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MIN_PRICE` | 0.10 | Minimum stock price filter |
| `WORKERS` | 20 | Parallel fetch threads |
| `OUTPUT_DIR` | docs/data | Output directory for JSON |

## Costs

GitHub Actions free tier provides 2,000 minutes/month. Each scan uses roughly 20–30 minutes, so 5 scans/week ≈ 100–150 min/month — well within the free tier.

---

*General information only. Not personal financial advice.*
