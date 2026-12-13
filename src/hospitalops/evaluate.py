"""Rolling-origin evaluation: refit at every origin, score the next HORIZON months."""
import numpy as np
import pandas as pd

from . import config
from .models import MODELS
from .series import mask_pandemic, per_day, validate


def forecast(y: pd.Series, model: str, h: int = config.HORIZON, drop_pandemic: bool = False) -> pd.Series:
    """Forecast monthly TOTALS for the h months after the end of `y`."""
    rate = per_day(validate(y))
    if drop_pandemic:
        rate = mask_pandemic(rate)
    pred = MODELS[model](rate, h)
    return pred * pred.index.days_in_month


def split(y: pd.Series):
    """Return (development, test_dates). The test months are the last TEST_MONTHS."""
    y = validate(y)
    need = config.MIN_TRAIN_MONTHS + config.VALIDATION_MONTHS + config.TEST_MONTHS
    if len(y) < need:
        raise ValueError(f"need at least {need} months, got {len(y)}")
    return y.iloc[: -config.TEST_MONTHS], y.index[-config.TEST_MONTHS :]


def backtest(y: pd.Series, models, first_target: pd.Timestamp, drop_pandemic: bool = False) -> pd.DataFrame:
    """One row per (model, origin, horizon). Every target is on or after `first_target`."""
    y = validate(y)
    rows = []
    start = y.index.get_loc(first_target)
    for origin_pos in range(start - 1, len(y) - 1):
        train = y.iloc[: origin_pos + 1]
        h = min(config.HORIZON, len(y) - origin_pos - 1)
        scale = float(np.abs(per_day(train).diff(12)).dropna().mean())
        for name in models:
            pred = forecast(train, name, h, drop_pandemic)
            for step, (date, value) in enumerate(pred.items(), start=1):
                rows.append((name, train.index[-1], date, step, float(y.loc[date]), float(value),
                             scale * date.days_in_month))
    return pd.DataFrame(rows, columns=["model", "origin", "date", "horizon", "actual", "forecast", "scale"])


def score(results: pd.DataFrame, by=("model",)) -> pd.DataFrame:
    d = results.assign(
        err=results.forecast - results.actual,
    )
    d = d.assign(ae=d.err.abs(), se=d.err**2, ape=d.err.abs() / d.actual * 100,
                 ase=d.err.abs() / d.scale)
    g = d.groupby(list(by))
    return pd.DataFrame({
        "mae": g.ae.mean(), "rmse": np.sqrt(g.se.mean()), "mape": g.ape.mean(),
        "mase": g.ase.mean(), "bias": g.err.mean(), "n": g.size(),
    }).reset_index()


def choose(validation_scores: pd.DataFrame) -> str:
    """Lowest primary metric wins. The baseline can win; that is a valid result."""
    s = validation_scores.set_index("model")[config.PRIMARY_METRIC]
    return str(s.idxmin())


def skill_interval(results: pd.DataFrame, model: str, n_boot: int = 2000, block: int = config.HORIZON):
    """Improvement in MASE over the baseline, with a 95% moving-block bootstrap over origins."""
    d = results.assign(ase=(results.forecast - results.actual).abs() / results.scale)
    per_origin = d.groupby(["origin", "model"]).ase.mean().unstack()
    diff = (per_origin[config.BASELINE] - per_origin[model]).to_numpy()
    rng = np.random.default_rng(config.SEED)
    n = len(diff)
    block = min(block, n)
    starts = rng.integers(0, n - block + 1, size=(n_boot, int(np.ceil(n / block))))
    samples = np.array([np.concatenate([diff[s : s + block] for s in row])[:n].mean() for row in starts])
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


def interval_ratios(validation: pd.DataFrame, model: str, level: float = 0.8) -> pd.DataFrame:
    """Empirical interval per horizon, from validation errors only (never from test)."""
    d = validation[validation.model == model]
    ratio = d.actual / d.forecast
    q = [(1 - level) / 2, 1 - (1 - level) / 2]
    out = ratio.groupby(d.horizon).quantile(q).unstack()
    out.columns = ["lower", "upper"]
    return out


def coverage(test: pd.DataFrame, ratios: pd.DataFrame, model: str) -> float:
    d = test[test.model == model].join(ratios, on="horizon")
    return float(((d.actual >= d.forecast * d.lower) & (d.actual <= d.forecast * d.upper)).mean())


def interval_score(test: pd.DataFrame, ratios: pd.DataFrame, model: str, level: float = 0.8) -> float:
    """Winkler interval score (lower is better): width plus a penalty for each miss."""
    d = test[test.model == model].join(ratios, on="horizon")
    low, high = d.forecast * d.lower, d.forecast * d.upper
    miss = np.maximum(low - d.actual, 0) + np.maximum(d.actual - high, 0)
    return float(((high - low) + 2 / (1 - level) * miss).mean())
