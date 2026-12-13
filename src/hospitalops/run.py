"""Run the study. Validation only by default; the test months need --final.

    python -m hospitalops.run --synthetic
    python -m hospitalops.run --csv data/processed/ae_monthly.csv --column total_attendances --final
"""
import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config, evaluate, series
from .models import MODELS

STYLE = {"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
         "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300}


def figure(y, test, chosen, path, synthetic):
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.plot(y.index, y / 1e6, color="black", lw=1, label="Observed")
        one = test[(test.model == chosen) & (test.horizon == 1)]
        ax.plot(one.date, one.forecast / 1e6, color="#2a78d6", lw=1.2, label=f"{chosen}, 1 month ahead")
        ax.set_ylabel("Count per month (millions)")
        if synthetic:
            ax.set_title("SYNTHETIC DATA")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv")
    source.add_argument("--synthetic", action="store_true")
    p.add_argument("--column", default="total_attendances")
    p.add_argument("--final", action="store_true", help="evaluate the frozen test months")
    p.add_argument("--out", default="reports")
    a = p.parse_args(argv)

    y = series.synthetic() if a.synthetic else series.load_tidy(a.csv, a.column)
    name = "synthetic" if a.synthetic else a.column
    out = Path(a.out) / name
    out.mkdir(parents=True, exist_ok=True)

    development, test_dates = evaluate.split(y)
    first_validation = development.index[-config.VALIDATION_MONTHS]
    validation = evaluate.backtest(development, MODELS, first_validation)
    scores = evaluate.score(validation)
    validation.to_csv(out / "validation_forecasts.csv", index=False)
    chosen = evaluate.choose(scores)
    scores.to_csv(out / "validation_scores.csv", index=False)
    evaluate.score(evaluate.backtest(development, MODELS, first_validation, drop_pandemic=True)).to_csv(
        out / "validation_scores_pandemic_masked.csv", index=False)

    record = {
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": name, "synthetic": a.synthetic, "months": len(y),
        "first_month": str(y.index[0].date()), "last_month": str(y.index[-1].date()),
        "data_sha256": hashlib.sha256(y.to_csv().encode()).hexdigest(),
        "chosen_on_validation": chosen, "final": a.final,
        "python": platform.python_version(), "pandas": pd.__version__,
    }
    print(scores.round(3).to_string(index=False))
    print(f"chosen on validation: {chosen}")

    if a.final:
        marker = out / "test_used.json"
        if marker.exists():
            previous = json.loads(marker.read_text())
            if previous["data_sha256"] != record["data_sha256"] or previous["chosen_on_validation"] != chosen:
                raise SystemExit("The test months were already used with other data or another model. "
                                 "Report that run, or document why you are reopening it.")
        test = evaluate.backtest(y, sorted({chosen, config.BASELINE, "naive"}), test_dates[0])
        test.to_csv(out / "test_forecasts.csv", index=False)
        evaluate.score(test).to_csv(out / "test_scores.csv", index=False)
        evaluate.score(test, by=("model", "horizon")).to_csv(out / "test_scores_by_horizon.csv", index=False)
        ratios = evaluate.interval_ratios(validation, chosen)
        mean, low, high = evaluate.skill_interval(test, chosen) if chosen != config.BASELINE else (0, 0, 0)
        record.update(mase_gain_over_baseline=mean, gain_ci95=[low, high],
                      interval80_test_coverage=evaluate.coverage(test, ratios, chosen),
                      interval80_score=evaluate.interval_score(test, ratios, chosen),
                      interval80_score_baseline=evaluate.interval_score(
                          test, evaluate.interval_ratios(validation, config.BASELINE), config.BASELINE))
        figure(y, test, chosen, out / "test_forecasts.png", a.synthetic)
        marker.write_text(json.dumps(record, indent=2))
        print(evaluate.score(test).round(3).to_string(index=False))

    (out / "run_record.json").write_text(json.dumps(record, indent=2))
    return record


if __name__ == "__main__":
    main()
