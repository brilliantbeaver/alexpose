"""Recreate local extraction queues from the frozen review keys, without changing a ledger."""

import argparse
import json
from pathlib import Path

import pandas as pd

from aaai_gait.draft04_cohort import OUT, CACHE, ROOT, EXAMPLE
from draft04_cohort_attrition import schedule


def plans():
    full = schedule()
    selected = pd.read_csv(OUT / "review_key.csv")[["sequence_id", "review_id"]]
    added = pd.read_csv(OUT / "full_additional_review_key.csv")[
        ["sequence_id", "review_id"]
    ]
    new = pd.read_csv(OUT / "full_retrieved_schedule.csv")
    full = full[full.pre_pose_status.eq("candidate")].copy()
    full.csv_path = full.csv_path.map(lambda x: str(ROOT / x))
    reduced = selected.merge(
        full, on="sequence_id", how="inner", validate="one_to_one"
    ).sort_values("review_id")
    rest = added.merge(
        full, on="sequence_id", how="inner", validate="one_to_one"
    ).sort_values("review_id")
    original = rest[~rest.sequence_id.isin(new.sequence_id)]
    recovered = rest[rest.sequence_id.isin(new.sequence_id)]
    assert (len(reduced), len(original), len(recovered), len(full)) == (
        303,
        1364,
        19,
        1686,
    )
    CACHE.mkdir(parents=True, exist_ok=True)
    queues = {
        "replay_all": full,
        "replay_short": reduced,
        "replay_additional": original,
        "replay_recovered": recovered,
        "replay_example": full[full.sequence_id.eq(EXAMPLE)],
    }
    for name, rows in queues.items():
        rows.to_csv(CACHE / (name + ".csv"), index=False)
    return queues


if __name__ == "__main__":
    for name, rows in plans().items():
        print(name, len(rows), int(rows.n_frames.sum()))
