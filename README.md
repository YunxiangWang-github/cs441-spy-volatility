# SPY Five-Session Volatility Classification

CS441 Applied Machine Learning final project. Classify future five-session SPY volatility as low, medium, or high using information available after the current close. This is a retrospective educational experiment.

## Included

- `src/spyvol/`: acquisition, validation, feature engineering, purged temporal splits, model selection, and frozen holdout evaluation.
- `analysis/holdout_analysis.py`: paired moving-block bootstrap and error analysis.
- `tests/`: synthetic software checks, separate from the real market-data experiment.
- `config.json`: experiment configuration.
- `DATA_CARD.md`: provenance, data acquisition context, target, splits, and limitations.
- `results/holdout_analysis/`: aggregate results and figures from the completed experiment.

Provider observations, per-session predictions, fitted models, and the course report are excluded. Paths to `data/` and `runs/` in the data card refer to artifacts generated locally by the workflow below.

## Reproduce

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

## Experiment

Raw sample: 5,283 daily observations, 2005-01-03 through 2025-12-31. After warmup, incomplete targets, and boundary purging: 3,458 training, 1,253 validation, and 497 test examples. Training-only volatility tertiles define fixed class boundaries. Target volatility is annualized RMS of the next five adjusted-close log returns.

Compare majority and persistence baselines, standardized Logistic Regression, and Random Forest, with price-only and extended range/volume features. Select hyperparameters and the primary model using validation Macro F1 only; retained models are not refitted on validation before testing.

Primary price-only Random Forest holdout Macro F1: **0.5574**. Persistence: **0.4564**; price-only Logistic Regression: **0.5530**. Paired 20-session block-bootstrap 95% interval for the primary-minus-persistence difference: **[0.0205, 0.1603]**; primary-minus-logistic: **[-0.0313, 0.0435]**. These intervals condition on fixed fitted models and the observed period. High-volatility recall is 51.22%. The extended-feature forest obtains a higher test F1 (0.5882), but is not substituted as the primary model after seeing the holdout.

Historical adjusted-price revisions, overlapping targets, one ETF, and regime shifts limit interpretation. No live deployment or profitability claim is made. The original prospective-data proposal was changed to a historical holdout; this was not a prospective evaluation.

## Assistance

OpenAI Codex assisted with implementation, software checks, analysis, and report preparation. The student is responsible for reviewing and explaining the submitted work.
