"""The one data format every module uses: a monthly pandas Series of counts."""
import numpy as np
import pandas as pd

from . import config


def validate(y: pd.Series) -> pd.Series:
    """Require a gap-free, month-start, strictly positive series."""
    if not isinstance(y.index, pd.DatetimeIndex):
        raise ValueError("index must be a DatetimeIndex")
    y = y.sort_index()
    expected = pd.date_range(y.index[0], y.index[-1], freq="MS")
    if not y.index.equals(expected):
        raise ValueError("series must have exactly one value per month, dated on the 1st")
    if y.isna().any() or (y <= 0).any():
        raise ValueError("values must be present and positive")
    y = y.astype(float)
    y.index.freq = "MS"
    return y


def per_day(y: pd.Series) -> pd.Series:
    """Monthly totals depend on month length, so models work on the daily rate."""
    return y / y.index.days_in_month


def mask_pandemic(rate: pd.Series) -> pd.Series:
    """Replace pandemic months with a value built only from EARLIER months.

    Used for the with/without sensitivity analysis. Each masked month takes the
    value 12 months before it (already masked if that was also a pandemic month).
    """
    out = rate.copy()
    start, end = config.PANDEMIC
    for t in out.index[(out.index >= start) & (out.index <= end)]:
        prev = t - pd.DateOffset(years=1)
        if prev in out.index:
            out.loc[t] = out.loc[prev]
    return out


def synthetic(n: int = 180, start: str = "2011-01-01", seed: int = config.SEED) -> pd.Series:
    """SYNTHETIC data for tests and demos. Not NHS data."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="MS")
    t = np.arange(n)
    rate = 60000 + 60 * t + 2500 * np.sin(2 * np.pi * (idx.month - 3) / 12) + rng.normal(0, 800, n)
    return validate(pd.Series(np.round(rate * idx.days_in_month), index=idx, name="synthetic"))


def load_tidy(path: str, column: str) -> pd.Series:
    """Read a tidy CSV with a `date` column and one column of monthly counts."""
    frame = pd.read_csv(path, parse_dates=["date"])
    return validate(frame.set_index("date")[column].rename(column))


NHS_COLUMNS = {
    "type1_attendances": ("A&E attendances", "Type 1 Departments - Major A&E"),
    "total_attendances": ("A&E attendances", "Total Attendances"),
    "total_emergency_admissions": ("Emergency Admissions", "Total Emergency Admissions"),
}


def load_nhs_xls(path: str) -> pd.DataFrame:
    """Parse the 'Activity' sheet of NHS England's Monthly A&E Time Series workbook."""
    import xlrd

    book = xlrd.open_workbook(path)
    sheet = book.sheet_by_name("Activity")
    header = next(r for r in range(sheet.nrows) if "Period" in sheet.row_values(r))
    names = [str(v).strip() for v in sheet.row_values(header)]
    period = names.index("Period")
    # The first 'Type 1 Departments - Major A&E' column is the attendance one.
    positions = {key: names.index(label) for key, (_, label) in NHS_COLUMNS.items()}
    parts = [names.index(label) for label in (
        "Type 1 Departments - Major A&E", "Type 2 Departments - Single Specialty",
        "Type 3 Departments - Other A&E/Minor Injury Unit")]

    dates, rows = [], []
    for r in range(header + 1, sheet.nrows):
        values = sheet.row_values(r)
        if not isinstance(values[period], float):
            continue
        dates.append(xlrd.xldate_as_datetime(values[period], book.datemode))
        total = values[positions["total_attendances"]]
        if abs(sum(values[i] for i in parts) - total) > 1:
            raise ValueError(f"attendance types do not add to the total in row {r + 1}")
        rows.append({key: values[i] for key, i in positions.items()})
    frame = pd.DataFrame(rows, index=pd.DatetimeIndex(dates, name="date"))
    for column in frame:
        validate(frame[column])
    return frame
