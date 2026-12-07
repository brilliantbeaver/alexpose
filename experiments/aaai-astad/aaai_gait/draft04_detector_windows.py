"""Visible-only window construction for the missing-leg detection challenge."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import JOINTS, file_sha256, load_pose, normalize_window

EXPERIMENT = Path(__file__).resolve().parents[1]
FPS = 15.0
SCENARIOS = tuple((side, start) for side in ("left", "right") for start in (0, 8, 16, 24))
SIDES = {"left": (25, 27, 29, 31), "right": (26, 28, 30, 32)}
QUARANTINE = {
    "cljxlvf5h003a3n6lqssm40es", "cljxlvp0c003e3n6lhbqb87qc",
    "cljxlw9dn003i3n6l27b3p6y1", "cljxlwvyd003n3n6ljo58d6s9",
}


def footprint(side, start, joint=None):
    if (side, start) not in SCENARIOS:
        raise ValueError("Unknown side or start")
    joints = SIDES[side] if joint is None else (joint,)
    if not set(joints).issubset(SIDES[side]):
        raise ValueError("The single joint must belong to the requested side")
    mask = np.zeros((32, 16), dtype=bool)
    mask[start:start + 8, [JOINTS.index(j) for j in joints]] = True
    return mask


@dataclass(frozen=True)
class RawWindow:
    """Raw selected landmarks inside one half-open window, before resampling."""
    xy: np.ndarray
    confidence: np.ndarray
    decoded: np.ndarray
    frames: np.ndarray
    times: np.ndarray
    start_seconds: float
    width: int
    height: int

    def coordinates(self, side=None, start=None, joint=None):
        """Return [32,16,2] in torso units, with all unavailable samples as NaN."""
        xy = np.asarray(self.xy, dtype=np.float64).copy()
        visible = self.decoded[:, None] & np.isfinite(self.confidence) & (self.confidence >= .5)
        visible &= np.isfinite(xy).all(axis=2)
        visible &= (xy[..., 0] >= 0) & (xy[..., 0] < self.width)
        visible &= (xy[..., 1] >= 0) & (xy[..., 1] < self.height)
        hidden = np.zeros((32, 16), dtype=bool)
        if side is not None:
            hidden = footprint(side, start, joint)
            relative_samples = (self.times - self.start_seconds) * FPS
            in_gap = (relative_samples >= start - 1e-7) & (relative_samples < start + 8 - 1e-7)
            visible[np.ix_(in_gap, hidden.any(axis=0))] = False
        xy[~visible] = np.nan
        grid = self.start_seconds + np.arange(32) / FPS
        out = np.full((32, 16, 2), np.nan, dtype=np.float32)
        if len(xy):
            right = np.searchsorted(self.times, grid - 1e-8)
            safe = right.clip(0, len(xy) - 1)
            exact = (right < len(xy)) & np.isclose(self.times[safe], grid, rtol=0, atol=1e-8)
            out[exact] = xy[safe[exact]]
            between = ~exact & (right > 0) & (right < len(xy))
            r = right[between]
            l = r - 1
            adjacent = self.frames[r] == self.frames[l] + 1
            q = np.flatnonzero(between)[adjacent]
            r, l = r[adjacent], l[adjacent]
            t = ((grid[q] - self.times[l]) / (self.times[r] - self.times[l]))[:, None, None]
            out[q] = (1 - t) * xy[l] + t * xy[r]
        out[hidden] = np.nan
        return normalize_window(out)


def materialize(accepted_csv, experiment=EXPERIMENT):
    """Build disjoint windows only from the reviewed, fingerprinted sequence list."""
    frame = pd.read_csv(accepted_csv, keep_default_na=False)
    if frame.sequence_id.duplicated().any() or set(frame.sequence_id) & QUARANTINE:
        raise ValueError("Duplicate or quarantined sequence in the accepted table")
    windows, rows = [], []
    for row in frame.sort_values(["source_id", "sequence_id"]).itertuples(index=False):
        path = Path(experiment) / row.pose_path
        if file_sha256(path) != row.pose_sha256:
            raise ValueError(f"Pose fingerprint mismatch for {row.sequence_id}")
        pose = load_pose(path)
        frames = np.asarray(pose["frame_numbers"], dtype=int)
        fps = float(pose["fps"])
        if fps < FPS or len(frames) < 2:
            continue
        # Measured frame timestamps, if supplied by the pose producer. On constant-rate
        # sources the explicit one-based frame clock agrees with the decoder time.
        clock_key = next((key for key in ("decoded_times_seconds", "timestamps_seconds", "decoded_timestamps_s") if key in pose), None)
        clock_path = getattr(row, "clock_path", "")
        if clock_path:
            path = Path(experiment) / clock_path
            if file_sha256(path) != row.clock_sha256:
                raise ValueError(f"Decoder clock fingerprint mismatch for {row.sequence_id}")
            times = np.load(path, allow_pickle=False)
            clock_key = "per_frame_decoder_seconds"
        else:
            times = np.asarray(pose[clock_key], float) if clock_key else (frames - 1) / fps
        if len(times) != len(frames) or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
            raise ValueError(f"Unusable decoder clock for {row.sequence_id}")
        sample_count = int(np.floor((times[-1] - times[0]) * FPS + 1e-6)) + 1
        selected = np.asarray(pose["raw_xy"])[:, JOINTS, :]
        confidence = np.asarray(pose["confidence"])[:, JOINTS]
        for offset in range(0, sample_count - 31, 32):
            begin = times[0] + offset / FPS
            ix = (times >= begin - 1e-8) & (times < begin + 32 / FPS - 1e-8)
            windows.append(RawWindow(selected[ix], confidence[ix], np.asarray(pose["decoded"])[ix],
                                     frames[ix], times[ix], begin, int(row.width), int(row.height)))
            rows.append(dict(source_id=row.source_id, sequence_id=row.sequence_id, label=row.label,
                             start_seconds=begin, start_sample=offset, view=row.camera_views,
                             assistance=row.assistance, clock=clock_key or "constant_frame_rate"))
    return windows, pd.DataFrame(rows, columns=["source_id", "sequence_id", "label", "start_seconds",
                                               "start_sample", "view", "assistance", "clock"])
