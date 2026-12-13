# HospitalOps AI

Monthly A&E demand forecasting from NHS England public data.

**Research prototype. Not for operational or clinical decisions.**

## Results

Data: August 2010 to November 2026 (workbook published 10 December 2026). Model chosen on the
36 validation months, then scored once on December 2024 to November 2026.

| Series | Model | MAPE (%) | MASE | MASE gain over seasonal naive (95% CI) | 80% interval coverage |
| --- | --- | --- | --- | --- | --- |
| Total attendances | ETS (chosen) | 2.06 | 0.33 | 0.14 (0.07 to 0.21) | 97% |
| | Seasonal naive | 2.80 | 0.45 | | |
| | Naive | 3.03 | 0.48 | | |
| Emergency admissions | ETS (chosen) | 1.50 | 0.31 | 0.02 (-0.09 to 0.06) | 86% |
| | Seasonal naive | 1.51 | 0.31 | | |
| | Naive | 2.05 | 0.42 | | |

Errors are averaged over forecasts 1 to 6 months ahead.

80% interval score (Winkler: width plus a penalty for misses; lower is better). This is a secondary
measure added after the test months had been scored. No model or setting was changed.

| Series | ETS | Seasonal naive | Naive |
| --- | --- | --- | --- |
| Total attendances | 276,960 | 352,920 | 373,023 |
| Emergency admissions | 39,344 | 70,077 | 60,592 |

![Validation error by model](docs/figures/total_attendances/validation_model_comparison.png)

### Figures (`docs/figures/<series>/`)

| File | Shows |
| --- | --- |
| `eda_overview.png`, `eda_decomposition.png` | Level, season, growth, autocorrelation, STL (development months only) |
| `validation_model_comparison.png` | All five models, overall and by horizon |
| `validation_<model>.png` | One per model: forecast, forecast vs observed, errors over time, error spread |
| `test_error_by_horizon.png`, `test_intervals.png` | Chosen model and baselines on the test months |
| `lightgbm_feature_importance.png` | What the trees used |


- ETS beats "same month last year" for attendances.
- For emergency admissions the point forecast does **not** show a reliable gain. Its interval scores better,
  but that comparison was not planned in advance.
- The attendance intervals are too wide: 97% coverage for a nominal 80%.
- LightGBM did worst or near worst. Masking the pandemic months narrowed its gap considerably.

## Question

Can anything beat "same month last year" at forecasting monthly A&E demand 1 to 6 months ahead?

## Data

[NHS England, A&E Attendances and Emergency Admissions](https://www.england.nhs.uk/statistics/statistical-work-areas/ae-waiting-times-and-activity/),
monthly time series. Public aggregate data, no patient records. Raw files are not committed.

## Method, fixed before modelling (`src/hospitalops/config.py`)

- Models: naive, seasonal naive (baseline), damped Holt-Winters, SARIMA(0,1,1)(0,1,1,12), LightGBM on year-on-year change.
- Counts are converted to daily rates so month length does not distort them.
- Rolling origin, refit every month. 36 validation months choose the model. The last 24 months are a frozen test set.
- Primary metric: MASE over horizons 1 to 6.
- Pandemic months are reported both as observed and masked.
- 95% block-bootstrap interval for the gain over the baseline; 80% empirical forecast intervals.

## Run

```bash
pip install -e ".[dev]"
pytest
# put the NHS workbook in data/raw/
python -m hospitalops.prepare data/raw/<workbook>.xls
python -m hospitalops.run --csv data/processed/ae_monthly.csv --column total_attendances --final
python -m hospitalops.plots --csv data/processed/ae_monthly.csv --column total_attendances
python -m hospitalops.run --synthetic --final
Rscript r/validate_baselines.R   # independent base-R check of the baseline scores
streamlit run app.py
```

See [MODEL_CARD.md](MODEL_CARD.md) for intended use, failures and monitoring, and [DATA_CARD.md](DATA_CARD.md) for the data.

## Limits

National monthly totals only. No bed or length-of-stay data: the capacity view is a labelled simulation.
Reporting rules and provider coverage changed over the years.
Figures before June 2015 are NHS estimates built from weekly data. The backtest uses the latest
revised values, so it is slightly kinder than forecasting in real time.

## AI assistance

Written with help from Claude (Anthropic).

## Licence

Code: MIT (see [LICENSE](LICENSE)). Data: contains public sector information from NHS England,
licensed under the Open Government Licence v3.0. The data files are not part of this repository.
