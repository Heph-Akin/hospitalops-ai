# Data card: NHS England monthly A&E time series

| Item | Detail |
| --- | --- |
| Source | NHS England, A&E Attendances and Emergency Admissions, monthly time series |
| Coverage | England, August 2010 to November 2026 (196 months; workbook published 10 December 2026) |
| Unit | One national total per month |
| Fields used | Total attendances, total emergency admissions (type 1 attendances also parsed) |
| Personal data | None; aggregate counts |
| Checks in code | One value per month with no gaps, all positive, attendance types add to the total |
| Known limits | Before June 2015 estimated from weekly data; later revisions; provider coverage and rules changed |
| Not suitable for | Local staffing, patient-level work, other health systems |

The raw workbook is not committed. `run_record.json` stores a hash of each series used.
