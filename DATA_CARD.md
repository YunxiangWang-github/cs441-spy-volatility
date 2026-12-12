# Data card: self-constructed SPY volatility dataset

## Provenance

Provider: Yahoo Finance, raw SPY ETF historical daily observations, not a ready-made ML classification dataset. Downloaded at 2026-12-12T00:21:58.561146+00:00. Exact URL and response hash are in `data/source/download_receipt.json` and copied into `data/prepared/manifest.json`. Raw response SHA-256: `7b676faea9804bd31838e37c50d004b65f5d2c923fa876d73724dee49933b2f1`.

Period requested: 2005-01-01 inclusive to 2026-01-01 exclusive. Received 5,283 session rows from 2005-01-03 to 2025-12-31. Fields: open, high, low, close, adjusted close, volume. Exchange timezone is America/New_York; dates are exchange-local session dates. USD prices and share volume. No personal data.

The endpoint is unofficial and may become unavailable or return revised observations. This folder is a local coursework artifact; the project does not grant permission to redistribute provider data. For a public repository, retain code, data-card and acquisition instructions; keep provider raw/derived observations and fitted models local unless redistribution rights are confirmed. No public upload has occurred.

## Curation and quality

Provider fields and array lengths validated. Null/nonfinite/nonpositive observations, duplicate/unsorted dates, or inconsistent OHLC ranges cause a hard failure instead of silent row removal. Received data passes these checks (zero nulls and zero duplicate dates). Five-calendar-day maximum observed date gap; full exchange-calendar completeness has not been independently checked. Market closures are not filled with artificial rows. Downloaded values are not independent measurement validation from a second vendor.

No unobserved labels are imputed. Exclude 60 initial warmup rows, five incomplete final labels and ten label origins crossing temporal boundaries. 5,208 usable examples remain. Labels and all features are designed here rather than supplied by the provider.

## Target

Each origin is after the session close. Target is annualized root-mean-square of the next five adjusted-close log returns, `sqrt(252/5 × sum(r[t+k]^2, k=1..5))`. Fixed training tertiles 0.08539218331598013 and 0.15108621315127463 define low (<first), medium (>=first, <second), high (>=second). Class boundaries are descriptive historical regimes, not investor-specific risk limits.

## Partitions and leakage controls

- Training: origins 2005-03-31–2018-12-21, 3,458 examples; targets end by 2018-12-31.
- Validation: origins 2019-01-02–2023-12-21, 1,253 examples; targets end by 2023-12-29.
- Historical test held untouched until model selection: origins 2024-01-02–2025-12-23, 497 examples; targets end by 2025-12-31. Evaluated once after user authorization; results and immutable completion receipt are under runs/validation_v1/final_test/.

Training class counts: low 1,153; medium 1,152; high 1,153. Validation counts: low 281; medium 431; high 541. Following the authorized final evaluation, test counts are low150, medium224, high123. Validation accessed train/validation CSVs only. Final evaluation checked data, code, configuration and fitted-model hashes; its output folder cannot be overwritten by the CLI. Original preparation/selection manifests retain their pre-evaluation status text to preserve hashes; final_test/receipt.json is the completion authority.

## Features

Price-only: 1/5/20-session log returns; 5/10/20/60-session trailing RMS volatility; 5/20/60-session adjusted-close to moving-average gaps; trailing 20-session drawdown.

Additional: current raw (high-low)/close, trailing five-session mean of that range, one-session volume percentage change, volume-to-trailing-5/20-session-mean gaps. Current volume is known because prediction is after the close. Historical features can use observations from the preceding partition; this is legitimate past information, not future leakage.

## Limitations and intended use

Retrospective educational comparison on one broad-market ETF; not an actionable trading product. Adjustment revisions mean this is not a perfectly point-in-time historical backtest. Features avoid price levels but this does not remove every revision concern. Five-session outcomes overlap, so error rows are dependent; confidence comparisons must use time blocks. A single fixed validation interval can overfit the search; its score is not an unbiased final score. No profitability, transaction-cost, future-regime generalization or deployment claim is supported.

The practice proposal planned prospectively collected test observations. Since no collection occurred before implementation, this approved project instead constructs a historical holdout from raw observations. The report must disclose this change and must not describe it as a prospective evaluation.
