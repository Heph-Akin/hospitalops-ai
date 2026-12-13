"""EDA and evaluation charts, drawn only from saved data and saved forecasts.

    python -m hospitalops.plots --csv data/processed/ae_monthly.csv --column total_attendances

Run `hospitalops.run --final` first. EDA uses development months only. Test charts show only the
chosen model and the baselines, because no other model was scored on the test months.
"""
import argparse
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tsa.seasonal import STL

from . import config, evaluate, series
from .models import FEATURE_NAMES, fit_lightgbm

INK, GREY = "#1a1a19", "#8a897f"
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
# Colour, marker and line style together, so meaning never rests on colour alone.
LOOK = {
    "seasonal_naive": (GREY, "s", "--", "Seasonal naive"),
    "naive": (AQUA, "^", ":", "Naive"),
    "ets": (BLUE, "o", "-", "ETS"),
    "sarima": (ORANGE, "D", "-.", "SARIMA"),
    "lightgbm": (VIOLET, "v", (0, (5, 1)), "LightGBM"),
}
TITLES = {"total_attendances": "A&E attendances", "total_emergency_admissions": "emergency admissions"}
STYLE = {
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
    "axes.titlelocation": "left",
}
WIDTH = 5.9  # inches, about 15 cm


def _finish(fig, path, title, note, height_note=0.55):
    """Title on top, source footnote below, neither overlapping the panels."""
    h = fig.get_figheight()
    fig.tight_layout(rect=(0, height_note / h, 1, 1 - 0.45 / h))
    fig.text(0.01, 1 - 0.08 / h, "\n".join(textwrap.wrap(title, 78)), fontsize=11, va="top", color=INK)
    fig.text(0.01, 0.06 / h, "\n".join(textwrap.wrap(note, 112)), fontsize=7.5, va="bottom", color=INK)
    fig.savefig(path)
    plt.close(fig)


def _legend_above(ax, ncol, share=0.3):
    """Add empty headroom and put the legend in it, so it never covers data."""
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + (high - low) * share)
    ax.legend(frameon=False, ncol=ncol, loc="upper left", borderaxespad=0.1)


def _years(ax, every=2):
    ax.xaxis.set_major_locator(mdates.YearLocator(every))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def _shade_pandemic(ax):
    ax.axvspan(*config.PANDEMIC, color="#d9d8d2", alpha=0.6, lw=0)


def eda(y, out, label):
    dev, _ = evaluate.split(y)
    rate = series.per_day(dev) / 1000
    src = (f"Source: NHS England monthly A&E time series. Development months only "
           f"({dev.index[0]:%b %Y} to {dev.index[-1]:%b %Y}, n = {len(dev)}); test months are not explored.")
    normal = (rate.index < config.PANDEMIC[0]) | (rate.index > config.PANDEMIC[1])

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.4))
    ax = axes[0, 0]
    ax.plot(rate.index, rate, color=INK, lw=1)
    _shade_pandemic(ax)
    _years(ax, 3)
    ax.set_title("Daily average by month (grey: pandemic)")
    ax.set_ylabel("Per day (thousands)")

    ax = axes[0, 1]
    relative = rate / rate.rolling(12, center=True, min_periods=12).mean()
    relative = relative[normal].dropna()
    ax.boxplot([relative[relative.index.month == m] for m in range(1, 13)],
               medianprops={"color": BLUE, "lw": 1.5}, flierprops={"markersize": 3})
    ax.axhline(1, color=GREY, lw=0.8, ls="--")
    ax.set_xticks(range(1, 13), list("JFMAMJJASOND"))
    ax.set_title("Season: month vs its 12-month mean")
    ax.set_ylabel("Ratio (pandemic excluded)")

    ax = axes[1, 0]
    yoy = (rate / rate.shift(12) - 1).dropna() * 100
    ax.axhline(0, color=GREY, lw=0.8)
    ax.plot(yoy.index, yoy, color=INK, lw=1)
    _shade_pandemic(ax)
    _years(ax, 3)
    ax.set_title("Change on the same month a year before")
    ax.set_ylabel("Per cent")

    ax = axes[1, 1]
    plot_acf(rate.diff(12).dropna(), lags=24, ax=ax, title="Autocorrelation after seasonal difference",
             color=BLUE, vlines_kwargs={"colors": BLUE}, zero=False)
    ax.set_title("Autocorrelation after seasonal difference")
    ax.set_xlabel("Lag (months); shading is the 95% band")
    _finish(fig, out / "eda_overview.png", f"Exploring {label}: level, season, growth and memory", src)

    parts = STL(rate, period=12, robust=True).fit()
    fig, axes = plt.subplots(4, 1, figsize=(WIDTH, 5.6), sharex=True)
    for ax, values, name in zip(axes, (rate, parts.trend, parts.seasonal, parts.resid),
                                ("Observed", "Trend", "Seasonal", "Remainder")):
        ax.plot(rate.index, values, color=INK, lw=1)
        _shade_pandemic(ax)
        ax.set_ylabel(name)
    _years(axes[-1])
    _finish(fig, out / "eda_decomposition.png",
            f"STL decomposition of {label} (thousands per day)", src + " Grey band: pandemic months.")


def comparison(validation, out, label, chosen):
    scores = evaluate.score(validation).set_index("model").mase.sort_values()
    by_h = evaluate.score(validation, by=("model", "horizon"))
    note = (f"Validation: {validation.date.nunique()} target months "
            f"({validation.date.min():%b %Y} to {validation.date.max():%b %Y}), {len(scores)} models, "
            f"refit monthly. MASE: error scaled by the in-sample same-month-last-year error. Lower is better.")
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 3.5), gridspec_kw={"width_ratios": [1, 1.25]})
    for i, (model, value) in enumerate(scores.items()):
        colour, marker, _, name = LOOK[model]
        a.plot(value, i, marker=marker, color=colour, ms=7)
        a.annotate(f"{value:.2f}", (value, i), xytext=(8, -3), textcoords="offset points", fontsize=8)
    a.set_yticks(range(len(scores)), [LOOK[m][3] for m in scores.index])
    a.invert_yaxis()
    a.set_xlim(0, scores.max() * 1.25)
    a.set_xlabel("MASE, horizons 1 to 6")
    a.set_title("Overall")
    for model in scores.index:
        colour, marker, style, name = LOOK[model]
        part = by_h[by_h.model == model]
        b.plot(part.horizon, part.mase, color=colour, marker=marker, ls=style, ms=4, label=name)
    b.set_ylim(0)
    b.set_xlabel("Months ahead")
    b.set_title("By horizon")
    _legend_above(b, 2, 0.55)
    _finish(fig, out / "validation_model_comparison.png",
            f"{LOOK[chosen][3]} had the lowest validation error for {label}", note)


def diagnostics(validation, out, label):
    """One four-panel figure for every model, from validation forecasts."""
    for model in validation.model.unique():
        colour, marker, _, name = LOOK[model]
        d = validation[validation.model == model].assign(
            pct=lambda f: (f.forecast - f.actual) / f.actual * 100)
        one = d[d.horizon == 1]
        fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.2))

        ax = axes[0, 0]
        ax.plot(one.date, one.actual / 1e6, color=INK, lw=1, label="Observed")
        ax.plot(one.date, one.forecast / 1e6, color=colour, marker=marker, ms=3, lw=1, label=name)
        _years(ax, 1)
        ax.set_title("One month ahead")
        ax.set_ylabel("Per month (millions)")
        _legend_above(ax, 2, 0.25)

        ax = axes[0, 1]
        lo, hi = d[["actual", "forecast"]].min().min() / 1e6, d[["actual", "forecast"]].max().max() / 1e6
        ax.plot([lo, hi], [lo, hi], color=GREY, lw=0.8, ls="--")
        ax.scatter(d.actual / 1e6, d.forecast / 1e6, s=9, alpha=0.5, color=colour, marker=marker)
        ax.set_title("Forecast vs observed, all horizons")
        ax.set_xlabel("Observed (millions)")
        ax.set_ylabel("Forecast (millions)")

        ax = axes[1, 0]
        ax.axhline(0, color=GREY, lw=0.8)
        ax.scatter(d.date, d.pct, s=9, alpha=0.5, color=colour, marker=marker)
        _years(ax, 1)
        ax.set_title("Error over time (above 0: too high)")
        ax.set_ylabel("Per cent of observed")

        ax = axes[1, 1]
        ax.hist(d.pct, bins=20, color=colour, edgecolor="white")
        ax.axvline(0, color=INK, lw=0.8)
        ax.axvline(d.pct.mean(), color=INK, lw=1, ls="--")
        ax.set_title(f"Error spread (dashed: mean {d.pct.mean():+.1f}%)")
        ax.set_xlabel("Error, per cent")
        ax.set_ylabel("Forecasts")

        mase = evaluate.score(d).mase.iloc[0]
        _finish(fig, out / f"validation_{model}.png",
                f"{name}, {label}: validation MASE {mase:.2f}",
                f"Validation forecasts, {d.date.min():%b %Y} to {d.date.max():%b %Y}; {len(d)} forecasts, "
                f"{len(one)} at one month ahead. Source: NHS England; rolling origin, refit monthly.")


def test_charts(validation, test, out, label, chosen):
    by_h = evaluate.score(test, by=("model", "horizon"))
    span = f"{test.date.min():%b %Y} to {test.date.max():%b %Y}"
    fig, ax = plt.subplots(figsize=(WIDTH, 3.4))
    for model in by_h.model.unique():
        colour, marker, style, name = LOOK[model]
        part = by_h[by_h.model == model]
        ax.plot(part.horizon, part.mase, color=colour, marker=marker, ls=style, label=name)
    ax.set_ylim(0, by_h.mase.max() * 1.3)
    ax.set_xlabel("Months ahead")
    ax.set_ylabel("MASE (lower is better)")
    ax.legend(frameon=False, ncol=3, loc="upper center")
    n = by_h[by_h.model == chosen]
    _finish(fig, out / "test_error_by_horizon.png", f"Test error by horizon, {label}",
            f"Test months {span}, used once. Forecasts per horizon fall from {n.n.max()} to {n.n.min()}. "
            "Only the chosen model and the baselines were scored.")

    ratios = evaluate.interval_ratios(validation, chosen)
    one = test[(test.model == chosen) & (test.horizon == 1)]
    low, high = ratios.loc[1]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.4))
    ax.fill_between(one.date, one.forecast * low / 1e6, one.forecast * high / 1e6,
                    color=BLUE, alpha=0.2, lw=0, label="80% interval")
    ax.plot(one.date, one.forecast / 1e6, color=BLUE, lw=1.2, label=f"{LOOK[chosen][3]} forecast")
    ax.plot(one.date, one.actual / 1e6, color=INK, marker="o", ms=3, lw=0, label="Observed")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.set_ylabel("Per month (millions)")
    _legend_above(ax, 3, 0.18)
    all_cover = evaluate.coverage(test, ratios, chosen)
    inside = ((one.actual >= one.forecast * low) & (one.actual <= one.forecast * high)).sum()
    _finish(fig, out / "test_intervals.png",
            f"The 80% interval held {all_cover:.0%} of test values across all horizons ({label})",
            f"One month ahead shown ({inside} of {len(one)} inside); title figure pools horizons 1 to 6. "
            "Interval from validation errors only. Vertical axis does not start at zero.")


def importance(y, out, label):
    dev, _ = evaluate.split(y)
    model, _ = fit_lightgbm(series.per_day(dev))
    gain = pd.Series(model.booster_.feature_importance("gain"), index=FEATURE_NAMES)
    share = (gain / gain.sum() * 100).sort_values()
    fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
    ax.barh(share.index, share, color=VIOLET)
    for i, v in enumerate(share):
        ax.annotate(f"{v:.0f}%", (v, i), xytext=(3, -3), textcoords="offset points", fontsize=8)
    ax.set_xlim(0, share.max() * 1.12)
    ax.set_xlabel("Share of total split gain (per cent)")
    _finish(fig, out / "lightgbm_feature_importance.png",
            f"What LightGBM leaned on for {label}",
            f"One fit on all {len(dev)} development months. Split gain shows what the trees used, "
            "not what causes demand.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", required=True)
    p.add_argument("--column", default="total_attendances")
    p.add_argument("--reports", default="reports")
    p.add_argument("--out", default="docs/figures")
    a = p.parse_args(argv)
    y = series.load_tidy(a.csv, a.column)
    source = Path(a.reports) / a.column
    validation = pd.read_csv(source / "validation_forecasts.csv", parse_dates=["origin", "date"])
    test = pd.read_csv(source / "test_forecasts.csv", parse_dates=["origin", "date"])
    chosen = evaluate.choose(evaluate.score(validation))
    out = Path(a.out) / a.column
    out.mkdir(parents=True, exist_ok=True)
    label = TITLES.get(a.column, a.column.replace("_", " "))
    with plt.rc_context(STYLE):
        eda(y, out, label)
        comparison(validation, out, label, chosen)
        diagnostics(validation, out, label)
        test_charts(validation, test, out, label, chosen)
        importance(y, out, label)
    print(f"{len(list(out.glob('*.png')))} figures in {out}")


if __name__ == "__main__":
    main()
