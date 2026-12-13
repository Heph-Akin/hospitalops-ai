"""Choices fixed BEFORE any model sees the data. Change them only with a note in the README."""
import pandas as pd

HORIZON = 6                      # months ahead
VALIDATION_MONTHS = 36           # used to choose the model
TEST_MONTHS = 24                 # frozen; used once, for the chosen model and baselines
PRIMARY_METRIC = "mase"          # mean over horizons 1..HORIZON
BASELINE = "seasonal_naive"
MIN_TRAIN_MONTHS = 48
PANDEMIC = (pd.Timestamp("2020-03-01"), pd.Timestamp("2021-05-01"))
SEED = 2026
