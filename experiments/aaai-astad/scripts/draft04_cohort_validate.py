"""Verify final source counts, fold grouping, clock intersections and scoring-trace identities."""

import json
import re

import numpy as np
import pandas as pd

from aaai_gait.data import file_sha256
from aaai_gait.draft04_cohort import EXP, OUT


def validate():
    attr = pd.read_csv(OUT / "full_attrition.csv")
    accepted = pd.read_csv(OUT / "full_accepted_sequences.csv")
    flags = pd.read_csv(OUT / "full_window_schedule.csv")
    pairs = pd.read_csv(OUT / "full_window_intersections.csv")
    media = pd.read_csv(OUT / "encoding_reconciliation.csv")
    original = pd.read_csv(OUT / "sequences.csv")
    roles = pd.read_csv(OUT.parent / "detection/final_catalog_roles.csv").set_index(
        "source_id"
    )

    assert (
        len(attr) == 1874
        and attr.sequence_id.is_unique
        and attr.source_id.nunique() == 348
    )
    assert set(attr.loc[attr.fresh_pose_accepted, "sequence_id"]) == set(
        accepted.sequence_id
    )
    assert (len(accepted), accepted.source_id.nunique(), len(flags)) == (
        1601,
        321,
        5892,
    )
    assert (
        len(attr[attr.in_focal_folder]),
        len(attr[attr.in_focal_recording_cohort]),
    ) == (666, 674)
    assert (media.current_decodable.sum(), media.as_found_decodable.sum()) == (337, 332)
    assert len(original.label.unique()) == 12
    assert (
        attr.quarantined.sum() == 4
        and not attr.loc[attr.quarantined, "fresh_pose_accepted"].any()
    )
    kept = flags[flags.keep_source_clock_disjoint]
    for _, group in kept.groupby("source_id"):
        ordered = group.sort_values("start_seconds")
        assert np.all(
            ordered.start_seconds.to_numpy()[1:]
            >= ordered.end_seconds_exclusive.to_numpy()[:-1] - 1e-7
        )
    assert flags.loc[flags.label.eq("normal"), "keep_source_clock_disjoint"].all()
    for group, rows in pd.read_csv(OUT / "full_related_recordings.csv").groupby(
        "series"
    ):
        assert roles.loc[rows.source_id, "cluster_id"].nunique() == 1, group
    for copy in pd.read_csv(OUT / "reused_recordings.csv").itertuples():
        assert (
            roles.loc[copy.source_a, "recording_id"]
            == roles.loc[copy.source_b, "recording_id"]
        )
    sheet = pd.read_csv(OUT / "review_sheet_identities.csv")
    assert sheet.number_of_intervals.sum() == 1686
    trace = json.loads((OUT / "full_scoring_trace.json").read_text())
    for filename, digest in [
        ("recording_scores_path", "recording_scores_sha256"),
        ("role_table_path", "role_table_sha256"),
        ("per_sequence_rows_path", "per_sequence_rows_sha256"),
    ]:
        assert file_sha256(EXP / trace[filename]) == trace[digest]
    usable = attr[attr.sequence_has_windows_in_a_paired_recording]
    primary = usable[usable.in_focal_recording_cohort]
    assert (len(usable), usable.source_id.nunique(), usable.recording_id.nunique()) == (
        1601,
        321,
        317,
    )
    assert (
        len(primary),
        primary.source_id.nunique(),
        primary.recording_id.nunique(),
    ) == (578, 95, 94)
    for url in re.findall(r"\]\(([^)]+)\)", (OUT / "README.md").read_text()):
        if not url.startswith(("http://", "https://")):
            assert (OUT / url).exists(), url
    result = dict(
        folders=attr.label.nunique(),
        annotated_uploads=attr.source_id.nunique(),
        annotated_sequences=len(attr),
        accepted_uploads=accepted.source_id.nunique(),
        accepted_intervals=len(accepted),
        primary_recordings=primary.recording_id.nunique(),
        broad_recordings=usable.recording_id.nunique(),
        primary_scheduled_intervals=len(primary),
        broad_scheduled_intervals=len(usable),
        primary_intervals_with_finite_descriptor_in_all_eight=int(
            primary.visible_scenarios_any_descriptor.eq(8).sum()
        ),
        broad_intervals_with_finite_descriptor_in_all_eight=int(
            usable.visible_scenarios_any_descriptor.eq(8).sum()
        ),
        scheduled_windows=len(flags),
        clock_disjoint_windows=len(kept),
        overlapping_pairs=len(pairs),
        uploads_with_cross_annotation_window_overlap=pairs.source_id.nunique(),
        normal_windows_removed_for_cross_annotation_overlap=int(
            (flags.label.eq("normal") & ~flags.keep_source_clock_disjoint).sum()
        ),
        review_sheets=len(sheet),
        visual_screened_intervals=int(sheet.number_of_intervals.sum()),
        grouping_and_local_links_verified=True,
        input_sha256={
            n: file_sha256(OUT / n)
            for n in [
                "full_attrition.csv",
                "full_accepted_sequences.csv",
                "full_window_schedule.csv",
                "full_window_intersections.csv",
                "full_scoring_trace.json",
                "source_clock_rule.json",
                "review_sheet_identities.csv",
                "reused_recordings.csv",
                "full_related_recordings.csv",
            ]
        },
    )
    (OUT / "final_cohort_validation.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(
        result["broad_recordings"],
        result["primary_recordings"],
        "recording traces verified",
    )


if __name__ == "__main__":
    validate()
