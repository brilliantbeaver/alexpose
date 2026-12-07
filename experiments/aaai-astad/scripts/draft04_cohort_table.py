"""Build the compact cohort table from the completed per-sequence and recording traces."""

from aaai_gait.draft04_cohort import OUT
import pandas as pd


def render():
    rows = pd.read_csv(OUT / "full_funnel.csv")
    fields = [
        ("annotated", "uploads"),
        ("annotated", "sequences"),
        ("decodable_original", "uploads"),
        ("candidate_interval", "sequences"),
        ("fresh_pose_and_clock", "sequences"),
        ("fresh_pose_and_clock", "uploads"),
        ("available_normalized_input", "windows_with_observed_normalized_joint"),
    ]
    extra = "scheduled_in_paired_recording" in set(rows.stage)
    if extra:
        fields.append(("scheduled_in_paired_recording", "unique_recordings"))
    header = [
        "Folder",
        "Listed uploads",
        "Listed sequences",
        "Decoded uploads",
        "Eligible intervals",
        "Accepted intervals",
        "Accepted uploads",
        "Windows with an observed position",
    ]
    if extra:
        header.append("Paired recording IDs")
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(header) - 1)) + " |",
    ]
    for name, group in rows.groupby("condition"):
        by_stage = group.set_index("stage")
        numbers = [int(by_stage.loc[stage, field]) for stage, field in fields]
        lines.append("| " + " | ".join([name] + [f"{x:,}" for x in numbers]) + " |")
    text = "\n".join(lines) + "\n"
    narrative = """## Coverage of the complete schedule

The table counts each upload once within its folder. A decoded upload can still have an interval outside the file or an interval too short for a window. An accepted interval passed the five-frame inspection, full clock check and at least one raw pose detection. The window column counts individual windows containing at least one finite normalized position. The funnel also reports every scheduled window within the qualifying sequences. The detector applies its stricter descriptor and eight-scenario checks afterward. Counts in different folders can share an upload or recording ID. [Complete funnel](full_funnel.csv) · [Each annotated interval](full_attrition.csv) · [Coverage by view](full_coverage_by_camera_views.csv) · [Coverage by observed assistance](full_coverage_by_assistance.csv)

""" + text + "\n"
    interval = pd.read_csv(OUT / "full_attrition.csv")
    eligible = interval[interval.pre_pose_status.eq("candidate")]
    opportunities = int(eligible.joint_frame_opportunities.sum())
    confident = int(eligible.confident_joint_frames.sum())
    outside = int(eligible.out_of_image_confident_joint_frames.sum())
    accepted = interval[interval.fresh_pose_accepted]
    narrative += (
        f"Across {len(eligible):,} eligible intervals there were {opportunities:,} native joint-frame positions "
        f"for the 16 declared joints. Of {confident:,} finite positions with confidence at least 0.5, {outside:,} "
        f"were outside the decoded image. We kept those raw values for audit and marked them missing before fitting. "
        f"The pose and clock checks retained {len(accepted):,} intervals across {accepted.source_id.nunique()} uploads. "
        "[Upload-level trace](full_uploads.csv) · [Raw observation receipt](full_receipt.json)\n\n"
    )
    if (OUT / "full_window_schedule.csv").exists():
        flags = pd.read_csv(OUT / "full_window_schedule.csv")
        pairs = pd.read_csv(OUT / "full_window_intersections.csv")
        narrative += (
            f"The fixed all-folder schedule had {len(flags):,} windows. The source-clock-disjoint sensitivity kept "
            f"{flags.keep_source_clock_disjoint.sum():,}. Across different annotations, {len(pairs):,} window pairs "
            f"overlapped within {pairs.source_id.nunique()} uploads. [Complete window flags](full_window_schedule.csv) "
            "· [Intersecting pairs](full_window_intersections.csv)\n\n"
        )
    path = OUT / "README.md"
    opening = path.read_text()
    prefix = (
        opening.split("## Coverage of the complete schedule")[0]
        if "## Coverage of the complete schedule" in opening
        else opening.split("## From pixels to a window")[0]
    )
    suffix = opening[opening.index("## From pixels to a window") :]
    path.write_text(prefix + narrative + suffix)


if __name__ == "__main__":
    render()
