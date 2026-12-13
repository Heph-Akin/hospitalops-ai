"""SIMULATED bed occupancy driven by forecast admissions.

Public A&E data has no bed or length-of-stay information, so every quantity here
apart from the admissions forecast is an assumption set by the user.
"""
import numpy as np
import pandas as pd

from . import config


def simulate(admissions: float, days: int = 30, hospital_share: float = 0.005,
             mean_los: float = 5.0, beds: int = 200, runs: int = 500,
             seed: int = config.SEED) -> dict:
    """Daily occupancy for one notional hospital taking `hospital_share` of admissions.

    Arrivals are Poisson; each occupied bed is freed on a given day with
    probability 1 / mean_los (geometric length of stay).
    """
    if mean_los < 1 or beds <= 0 or not 0 < hospital_share <= 1:
        raise ValueError("need mean_los >= 1, beds > 0 and 0 < hospital_share <= 1")
    rng = np.random.default_rng(seed)
    daily = admissions * hospital_share / days
    occupied = rng.poisson(daily * mean_los, size=runs)        # start near steady state
    path = np.empty((runs, days), dtype=int)
    for day in range(days):
        occupied = occupied - rng.binomial(occupied, 1 / mean_los) + rng.poisson(daily, size=runs)
        path[:, day] = occupied
    q = np.percentile(path, [10, 50, 90], axis=0)
    return {
        "label": "SIMULATED",
        "daily": pd.DataFrame(q.T, columns=["p10", "median", "p90"], index=range(1, days + 1)),
        "probability_any_day_over_capacity": float((path > beds).any(axis=1).mean()),
        "mean_occupancy_rate": float(path.mean() / beds),
    }
