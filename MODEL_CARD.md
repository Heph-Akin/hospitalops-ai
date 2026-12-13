# Model card: HospitalOps A&E demand forecast

**Research prototype. Not for operational or clinical decisions.**

## Model
Damped Holt-Winters (ETS) on daily rates, refit every month, forecasting 1 to 6 months ahead.
Chosen over naive, seasonal naive, SARIMA and LightGBM on 36 validation months.

## Intended use
A portfolio demonstration of honest forecast evaluation on national monthly A&E totals for England.

## Out of scope
Trust or department staffing, daily or hourly demand, bed planning, patient-level use,
and any health system other than the one it was fitted on (including Nigeria).

## Data
NHS England monthly A&E time series, August 2010 to November 2026. Aggregate counts only.

## Performance (December 2024 to November 2026, used once)
| Series | MAPE | Seasonal naive MAPE | Reliable gain? |
| --- | --- | --- | --- |
| Total attendances | 2.06% | 2.80% | Yes |
| Emergency admissions | 1.50% | 1.51% | No |

## Known weaknesses
- The nominal 80% interval covered 97% of attendance test points, so it is too wide.
- Attendance forecasts ran low on average, more so at longer horizons.
- National totals hide local variation.
- Shocks such as a pandemic are not predicted.
- Backtest uses revised figures, which flatters accuracy slightly.

## Ethics
No personal data. Forecast errors matter if used for staffing, which is why this is not for operational use.

## Failure analysis (test months, one month ahead)
| Series | Worst months (forecast minus observed, % of observed) |
| --- | --- |
| Total attendances | Sep 2026 -4.6, Jan 2025 +4.0, Feb 2026 +3.1 |
| Emergency admissions | May 2026 +3.8, Sep 2026 -3.4, Aug 2025 +2.9 |

No cause is claimed; the data holds no explanatory variables.

## Monitoring plan (not implemented)
When NHS England publishes a month: score the earlier forecasts, track rolling 12-month MASE against
seasonal naive, and review the model if it is worse than the baseline for 3 months running or if
interval coverage drifts far from 80%. Any change needs new, unseen months to test it.
