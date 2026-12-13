"""Forecasters. Each takes a training series of daily rates and returns `h` future rates.

No forecaster receives anything dated after the forecast origin, by construction.
"""
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from . import config

LAGS = (1, 2, 3, 6, 12)


def _future_index(train: pd.Series, h: int) -> pd.DatetimeIndex:
    return pd.date_range(train.index[-1], periods=h + 1, freq="MS")[1:]


def naive(train, h):
    return pd.Series(train.iloc[-1], index=_future_index(train, h))


def seasonal_naive(train, h):
    last_year = train.iloc[-12:].to_numpy()
    return pd.Series([last_year[i % 12] for i in range(h)], index=_future_index(train, h))


def ets(train, h):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(
            train, trend="add", damped_trend=True, seasonal="add",
            seasonal_periods=12, initialization_method="estimated",
        ).fit()
    return pd.Series(np.asarray(fit.forecast(h)), index=_future_index(train, h))


def sarima(train, h):
    """Airline model, SARIMA(0,1,1)(0,1,1,12): a fixed, conventional specification."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = SARIMAX(train, order=(0, 1, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False)
    return pd.Series(np.asarray(fit.forecast(h)), index=_future_index(train, h))


def _features(history: list, month: int) -> list:
    """Features for the next year-on-year change, from past changes only."""
    return [history[-lag] for lag in LAGS] + [np.mean(history[-3:]), month]


def fit_lightgbm(train):
    """Fit the boosted trees; return (model, past year-on-year changes)."""
    change = (train - train.shift(12)).dropna()
    values = list(change)
    start = max(LAGS)
    X = [_features(values[:i], change.index[i].month) for i in range(start, len(values))]
    model = LGBMRegressor(
        n_estimators=200, learning_rate=0.03, num_leaves=7, min_child_samples=8,
        random_state=config.SEED, verbose=-1, deterministic=True, n_jobs=1,
    ).fit(np.array(X), np.array(values[start:]))
    return model, values


FEATURE_NAMES = [f"change {lag} mo ago" for lag in LAGS] + ["mean of last 3 changes", "calendar month"]


def lightgbm(train, h):
    """Boosted trees on the year-on-year change, forecast recursively.

    Trees cannot extrapolate a trend, so they predict y[t] - y[t-12] instead of y[t].
    """
    model, values = fit_lightgbm(train)

    levels = list(train)
    index = _future_index(train, h)
    out = []
    for date in index:
        step = float(model.predict(np.array([_features(values, date.month)]))[0])
        level = levels[-12] + step
        values.append(step)
        levels.append(level)
        out.append(level)
    return pd.Series(out, index=index)


MODELS = {
    "naive": naive,
    "seasonal_naive": seasonal_naive,
    "ets": ets,
    "sarima": sarima,
    "lightgbm": lightgbm,
}
