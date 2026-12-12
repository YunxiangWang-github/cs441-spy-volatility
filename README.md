# Forecasting SPY Volatility Regimes

**Can recent market behavior help distinguish a calm week from a turbulent one?**

This project predicts whether SPY's next five trading sessions will have **low, medium, or high realized volatility**, using only information available after the current session closes. It turns raw historical market observations into a classification dataset, compares simple baselines with machine learning models, and evaluates frozen models on a later historical period.

The main result: a validation-selected Random Forest reaches **0.5574 test Macro F1**, compared with **0.4564** for a recent-volatility persistence baseline. That improvement comes with an important limit: the model identifies only **51.22% of high-volatility outcomes**.

[Explore the results](#results-and-what-they-mean) · [Understand the data](DATA_CARD.md) · [Reproduce the experiment](#reproduce-the-experiment)

## Why predict volatility?

Predicting the direction of a price move and anticipating the size of market fluctuations are different problems. A market can move sharply in either direction; a volatility forecast asks how turbulent the coming period may be.

The intended use is an after-close risk-awareness tool: summarize recent market behavior and estimate a volatility category for the next five sessions. This repository implements and evaluates the ML component. It does not include a deployed monitoring interface, a trading strategy, or evidence of profitability.

Five trading sessions give the task an approximately one-week horizon. Three categories provide a compact output for a potential interface, while training-only thresholds give the categories a reproducible definition. These are historical statistical regimes, not personalized risk limits.

### Why SPY, and why these models?

SPY provides one clearly defined broad-market ETF and a long daily history, keeping the experiment focused on temporal generalization. Working with raw OHLCV and adjusted-close records also makes feature construction, labeling, and data quality checks explicit.

A useful model should improve on a plausible simple rule. The **persistence baseline** assumes that the next five sessions resemble the previous five in volatility. Logistic Regression tests whether a linear decision boundary adds value; Random Forest tests whether nonlinear relationships help. A majority-class baseline provides a lower reference point.

Two feature groups test another design question: **do daily trading ranges and volume add information beyond trailing price behavior?** The primary model is selected on validation performance before the final holdout is evaluated.

## How the experiment works

```mermaid
flowchart LR
    A[Raw daily SPY observations] --> B[Validate records]
    B --> C[Trailing features and future labels]
    C --> D[Purged chronological splits]
    D --> E[Train and select on validation]
    E --> F[Freeze models and hashes]
    F --> G[Evaluate historical holdout once]
    G --> H[Analyze uncertainty and failures]
```

### Define the prediction task

Each prediction is made **after session t closes**, so the current session's OHLCV information is available. The target is annualized RMS volatility of the next five adjusted-close log returns:

```text
r[t] = log(AdjustedClose[t] / AdjustedClose[t-1])
future_vol[t] = sqrt((252 / 5) * sum(r[t+k]^2 for k = 1, ..., 5))
```

This is a root-mean-square realized-volatility measure, rather than a demeaned sample standard deviation. Training-set tertiles define fixed boundaries:

| Class | Future annualized volatility |
|---|---|
| Low | Below 8.54% |
| Medium | 8.54% to below 15.11% |
| High | 15.11% or above |

The displayed cutoffs are rounded; exact values are in [DATA_CARD.md](DATA_CARD.md). Values equal to a boundary enter the higher class.

**Price features (11):** trailing 1/5/20-session returns, 5/10/20/60-session RMS volatility, 5/20/60-session moving-average gaps, and 20-session drawdown.

**Additional range/volume features (5):** current and five-session average intraday range, one-session volume change, and volume-to-trailing-average gaps over 5 and 20 sessions.

### Preserve the order of time

Randomly mixing adjacent rows would obscure the intended question: can a model trained on earlier data work on a later period? Future five-session labels also overlap, so even a chronological split needs boundary checks.

| Partition | Forecast-origin dates | Examples | Role |
|---|---|---:|---|
| Training | 2005-03-31–2018-12-21 | 3,458 | Fit thresholds, preprocessing, and models |
| Validation | 2019-01-02–2023-12-21 | 1,253 | Choose hyperparameters and the primary model |
| Historical test | 2024-01-02–2025-12-23 | 497 | Evaluate frozen models |

The raw download contains **5,283 sessions** from 2005-01-03 through 2025-12-31. Preparation excludes 60 warmup rows, five incomplete final outcomes, and ten origins whose label windows cross partition boundaries.

- A training or validation label must end before the next partition begins.
- Class thresholds and scaling are fitted on training data only.
- Trailing features may use earlier observations across a boundary; future targets may not cross it.
- Models are not refitted on validation before final evaluation, preserving the selected training setup.
- Source, dataset, configuration, code, and model hashes connect the experiment stages. Final evaluation rejects inconsistent inputs and refuses to overwrite its completed output directory.

These controls address feature timing and experimental separation. Historical adjusted-price revisions remain a limitation, so this is not a fully point-in-time backtest.

## Results and what they mean

The table includes all six retained configurations. **The primary model was chosen by validation Macro F1**, not by the final test ranking. Macro F1 averages performance across the three classes, giving each class equal weight.

| Model | Features | Validation Macro F1 | Test Macro F1 | Test high-volatility recall |
|---|---|---:|---:|---:|
| Majority class | None | 0.1221 | 0.1546 | 0.00% |
| Volatility persistence | Trailing 5-session volatility | 0.5455 | 0.4564 | 42.28% |
| Logistic Regression | Price | 0.6225 | 0.5530 | 52.85% |
| **Random Forest — primary** | **Price** | **0.6353** | **0.5574** | **51.22%** |
| Logistic Regression | Price + range/volume | 0.6289 | 0.5504 | 51.22% |
| Random Forest | Price + range/volume | 0.6293 | 0.5882 | 52.03% |

![Validation and historical test Macro F1 for the six retained configurations](results/holdout_analysis/validation_test_f1.png)

### Improvement over persistence; limited evidence over Logistic Regression

The primary model improves test Macro F1 by **0.1010** over persistence. A paired moving-block bootstrap gives a 95% interval of **[0.0205, 0.1603]** for that difference.

Its advantage over price-only Logistic Regression is much smaller: **0.0044**, with an interval of **[-0.0313, 0.0435]**. This experiment does not establish a clear advantage over that simpler learned model.

The bootstrap uses the same resampled indices for both models, contiguous 20-session blocks, 2,000 replicates, and seed 441. Ten- and forty-session blocks provide sensitivity checks. Blocking accounts for temporal dependence more appropriately than resampling individual rows, although intervals remain conditional on the fitted models and observed period and approximate under regime shifts.

The extended-feature Random Forest has the highest test F1 (**0.5882**), but it was not the validation winner. That is a useful follow-up observation, not a reason to replace the preselected primary model after seeing the holdout.

### Where the primary model fails

![Primary Random Forest confusion matrix with counts and row percentages](results/holdout_analysis/primary_confusion.png)

The model correctly classifies **278 of 497** origins. Of **123 high-volatility outcomes**, it misses **60**: 25 are classified as low and 35 as medium. This makes sudden turbulence a substantial weakness for the intended risk-awareness use case.

Performance also varies by year: primary Macro F1 is **0.4668 in 2024** and **0.6108 in 2025**. A pooled score alone would hide that variation.

The practical takeaway is a qualified one: recent price behavior contains information that improves on a persistence rule in this historical holdout, but reliable detection of turbulent periods remains unresolved.

[Aggregate metrics, bootstrap intervals, and yearly results](results/holdout_analysis/)

## Reproduce the experiment

Use Python 3.12. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pytest -q
python run.py download --output data/reproduction_source
python run.py prepare --source data/reproduction_source/spy_yahoo_chart.json --receipt data/reproduction_source/download_receipt.json --output data/reproduction_prepared
python run.py validate --dataset data/reproduction_prepared --run runs/reproduction_v1
```

After validation selection is frozen, evaluate the historical holdout once:

```bash
python run.py final-test --dataset data/reproduction_prepared --run runs/reproduction_v1
python analysis/holdout_analysis.py --run runs/reproduction_v1 --output results/reproduction_analysis
```

These commands write local artifacts. Use new output directory names if a previous run exists: the pipeline rejects overwriting completed evaluations. Do not tune on holdout results. The unofficial Yahoo endpoint can change or rate-limit, and adjusted prices can be revised; a new download need not reproduce the original byte hashes exactly. See the data card for the original acquisition timestamp and SHA-256.

The public repository includes acquisition code and data documentation, rather than redistributing provider observations or fitted models. Download records and trained artifacts are generated locally. The original source was collected from Yahoo Finance on **2026-12-12 UTC**; [DATA_CARD.md](DATA_CARD.md) records provenance, exact thresholds, the original response hash, and limitations.

## Repository guide

| Path | Purpose |
|---|---|
| [`run.py`](run.py) | Entry point for acquisition, preparation, validation, and final evaluation |
| [`src/spyvol/`](src/spyvol/) | Data checks, feature/label construction, experiments, and CLI implementation |
| [`config.json`](config.json) | Temporal boundaries, seed, and hyperparameter search settings |
| [`analysis/holdout_analysis.py`](analysis/holdout_analysis.py) | Paired block bootstrap, yearly evaluation, and failure analysis |
| [`tests/`](tests/) | 23 software checks using synthetic fixtures, separate from empirical market results |
| [`results/holdout_analysis/`](results/holdout_analysis/) | Aggregate holdout results and figures |
| [`DATA_CARD.md`](DATA_CARD.md) | Data provenance, target definition, curation, and usage limitations |
| [`requirements-lock.txt`](requirements-lock.txt) | Pinned environment dependencies |

## Scope and limitations

This is a **retrospective study of one ETF**, originally developed for UIUC CS441 Applied Machine Learning. The initial proposal planned prospective data collection; the implemented project uses a historical holdout instead. Historical observations were collected after the evaluated period, so the results must not be interpreted as prospective performance.

Other limitations include adjusted-price revisions, overlapping targets, a single validation period, and possible regime shifts. Data checks cover nulls, duplicates, ordering, positive observations, and OHLC consistency; full exchange-calendar completeness and a second data vendor were not independently checked.

A useful next experiment would test the frozen design on genuinely new observations or another asset, with a predeclared evaluation protocol. No such experiment, trading-cost analysis, or deployed application is included here.

## References

- [Yahoo Finance SPY historical data](https://finance.yahoo.com/quote/SPY/history/)
- [Scikit-learn LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [Scikit-learn RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- [Moving-block bootstrap conceptual reference](https://bashtage.github.io/arch/bootstrap/generated/arch.bootstrap.MovingBlockBootstrap.html)
