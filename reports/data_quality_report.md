# Data quality report: us-shareprices-daily-SMALL.csv

- Records checked: 54,999 across 54 tickers (2020-04-20 to 2025-03-21)
- Records flagged: 11,917 (8,060 unique ticker-days)

| Check | Records flagged | Tickers affected |
|---|---:|---:|
| stale price (3+ days unchanged) | 7,705 | 34 |
| zero or negative volume | 2,996 | 17 |
| inconsistent open/high/low/close | 966 | 3 |
| abnormal price jump | 249 | 50 |
| price jump with share count change (check corporate action) | 1 | 1 |
