import numpy as np
import pandas as pd
import pytest

from hospitalops import capacity, config, evaluate, series
from hospitalops.models import MODELS


@pytest.fixture(scope="module")
def y():
    return series.synthetic()


@pytest.mark.parametrize("name", MODELS)
def test_forecasts_ignore_the_future(y, name):
    """Leakage check: changing data after the origin must not change the forecast."""
    cut = 120
    altered = y.copy()
    altered.iloc[cut:] *= 3
    a = evaluate.forecast(y.iloc[:cut], name)
    b = evaluate.forecast(altered.iloc[:cut], name)
    pd.testing.assert_series_equal(a, b)
    assert len(a) == config.HORIZON and a.index[0] == y.index[cut] and np.isfinite(a).all()


def test_split_keeps_test_months_out_of_development(y):
    development, test_dates = evaluate.split(y)
    assert development.index.max() < test_dates.min()
    assert len(test_dates) == config.TEST_MONTHS


def test_backtest_targets_follow_origins(y):
    first = y.index[-12]
    r = evaluate.backtest(y, ["naive", "seasonal_naive"], first)
    assert (r.date > r.origin).all() and r.date.min() == first and r.horizon.max() == config.HORIZON


def test_perfect_forecast_scores_zero():
    r = pd.DataFrame({"model": "m", "actual": [10.0, 20.0], "forecast": [10.0, 20.0], "scale": [1.0, 1.0]})
    s = evaluate.score(r).iloc[0]
    assert s.mae == 0 and s.mase == 0 and s.bias == 0


def test_gaps_are_rejected(y):
    with pytest.raises(ValueError):
        series.validate(y.drop(y.index[5]))


def test_pandemic_mask_changes_only_pandemic_months(y):
    y2 = series.synthetic(n=192)
    masked = series.mask_pandemic(y2)
    changed = y2.index[masked != y2]
    assert len(changed) and changed.min() >= config.PANDEMIC[0] and changed.max() <= config.PANDEMIC[1]


def test_more_beds_means_less_overflow():
    small = capacity.simulate(500_000, beds=50)
    large = capacity.simulate(500_000, beds=500)
    assert small["label"] == "SIMULATED"
    assert small["probability_any_day_over_capacity"] >= large["probability_any_day_over_capacity"]


def test_charts_are_drawn_for_every_model(tmp_path):
    from hospitalops import plots, run

    csv = tmp_path / "s.csv"
    y = series.synthetic()
    pd.DataFrame({"date": y.index, "synthetic_counts": y.values}).to_csv(csv, index=False)
    run.main(["--csv", str(csv), "--column", "synthetic_counts", "--final", "--out", str(tmp_path / "r")])
    plots.main(["--csv", str(csv), "--column", "synthetic_counts",
                "--reports", str(tmp_path / "r"), "--out", str(tmp_path / "f")])
    drawn = {p.stem for p in (tmp_path / "f" / "synthetic_counts").glob("*.png")}
    assert {"eda_overview", "test_intervals"} <= drawn
    assert {f"validation_{m}" for m in ("naive", "seasonal_naive", "ets", "sarima", "lightgbm")} <= drawn


def test_interval_score_penalises_misses():
    frame = pd.DataFrame({"model": "m", "horizon": 1, "forecast": [100.0, 100.0], "actual": [100.0, 130.0]})
    ratios = pd.DataFrame({"lower": [0.9], "upper": [1.1]}, index=pd.Index([1], name="horizon"))
    # widths 20 and 20; the second misses by 20, penalised at 2 / 0.2 = 10 per unit
    assert evaluate.interval_score(frame, ratios, "m") == pytest.approx(120.0)
