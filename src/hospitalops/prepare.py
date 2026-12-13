"""Turn the NHS workbook into the tidy CSV.

    python -m hospitalops.prepare data/raw/<workbook>.xls
"""
import sys
from pathlib import Path

from .series import load_nhs_xls

out = Path("data/processed/ae_monthly.csv")
out.parent.mkdir(parents=True, exist_ok=True)
frame = load_nhs_xls(sys.argv[1])
frame.to_csv(out)
print(f"{len(frame)} months, {frame.index[0]:%b %Y} to {frame.index[-1]:%b %Y} -> {out}")
