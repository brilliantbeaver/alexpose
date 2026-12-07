"""Count same-upload time intersections and mark an optional source-clock-disjoint schedule."""

import argparse

import pandas as pd

from aaai_gait.draft04_cohort import OUT
from aaai_gait.draft04_detector_windows import FPS, materialize


def schedule(stage):
    tag = "full_" + (stage + "_" if stage != "all" else "")
    accepted = OUT / (
        "full_accepted_" + (stage + "_" if stage != "all" else "") + "sequences.csv"
    )
    _, windows = materialize(accepted)
    ordered = windows.sort_values(
        ["source_id", "start_seconds", "sequence_id", "start_sample"]
    ).copy()
    ordered["end_seconds_exclusive"] = ordered.start_seconds + 32 / FPS
    result, conflicts = [], []
    for _, rows in ordered.groupby("source_id", sort=False):
        active = []
        retained = None
        for r in rows.itertuples(index=False):
            active = [
                a for a in active if a.end_seconds_exclusive > r.start_seconds + 1e-7
            ]
            for a in active:
                if a.sequence_id == r.sequence_id:
                    raise ValueError(
                        f"Overlapping windows in one sequence: {r.sequence_id}"
                    )
                conflicts.append(
                    dict(
                        source_id=r.source_id,
                        sequence_a=a.sequence_id,
                        start_sample_a=a.start_sample,
                        sequence_b=r.sequence_id,
                        start_sample_b=r.start_sample,
                        intersection_seconds=min(
                            a.end_seconds_exclusive, r.end_seconds_exclusive
                        )
                        - r.start_seconds,
                    )
                )
            active.append(r)
            keep = (
                retained is None
                or r.start_seconds + 1e-7 >= retained.end_seconds_exclusive
            )
            result.append(
                dict(
                    source_id=r.source_id,
                    sequence_id=r.sequence_id,
                    label=r.label,
                    start_sample=r.start_sample,
                    start_seconds=r.start_seconds,
                    end_seconds_exclusive=r.end_seconds_exclusive,
                    keep_source_clock_disjoint=keep,
                    conflicting_kept_sequence="" if keep else retained.sequence_id,
                    conflicting_kept_start_sample="" if keep else retained.start_sample,
                )
            )
            if keep:
                retained = r
    flags = pd.DataFrame(result)
    pairs = pd.DataFrame(
        conflicts,
        columns=[
            "source_id",
            "sequence_a",
            "start_sample_a",
            "sequence_b",
            "start_sample_b",
            "intersection_seconds",
        ],
    )
    flags.to_csv(OUT / f"{tag}window_schedule.csv", index=False)
    pairs.to_csv(OUT / f"{tag}window_intersections.csv", index=False)
    print(
        stage,
        len(flags),
        len(pairs),
        pairs.source_id.nunique(),
        int(flags.keep_source_clock_disjoint.sum()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["normal", "focal", "all"])
    schedule(parser.parse_args().stage)
