"""Refit and evaluate the within-prefix mixture on the expanded cohort."""
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from worldmodels.draft04_adaptive import execute

if __name__ == "__main__":
    summary = execute(PROJECT)
    print(summary[summary.panel.eq("seven other contexts")].to_string(index=False))
