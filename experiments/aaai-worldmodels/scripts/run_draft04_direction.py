"""Execute the paired motion-direction experiment from the shared draft04 cohort."""
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from worldmodels.draft04_direction import execute


if __name__ == "__main__":
    contrasts = execute(PROJECT)
    print(contrasts[contrasts.label.eq("normal")].to_string(index=False))
