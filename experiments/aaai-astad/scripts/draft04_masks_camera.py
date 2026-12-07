"""Training-mask sensitivity to simulated in-plane camera movement on reviewed normal windows."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from aaai_gait.data import JOINTS, file_sha256, normalize_window
from aaai_gait.draft04_detector_windows import materialize
from aaai_gait.draft04_masks import displacement_ranks, motion_masks
from aaai_gait.retained_prediction import patches

BASE = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("accepted", type=Path)
    parser.add_argument("--out", type=Path, default=BASE / "docs/draft04/evidence/prediction")
    args = parser.parse_args()
    windows, meta = materialize(args.accepted)
    if set(meta.label) != {"normal"}:
        raise ValueError("Camera sensitivity only uses accepted normal windows")
    # Work in torso units from the existing measurement grid. Translation, zoom
    # and rotation preserve confidence and measured support in this conditional test.
    clean = np.stack([w.coordinates() for w in windows])
    progress = np.arange(32) / 31
    offsets = np.stack([progress, .5 * progress], axis=1)[:, None, :]
    radians = np.deg2rad(5 * progress)
    rotation = np.stack([np.cos(radians), -np.sin(radians), np.sin(radians), np.cos(radians)], axis=1).reshape(32, 2, 2)
    alternatives = {
        "one torso width translation": clean + offsets[None],
        "five degrees roll": np.einsum("tij,ntkj->ntki", rotation, clean),
        "five percent zoom": clean * (1 + .05 * progress)[None, :, None, None],
    }
    def paired_draw(array):
        # Reset at each window: weighted sampling can consume different numbers
        # of random variates for two inputs despite an identical initial seed.
        return np.stack([motion_masks(w[None], seed=42 + i)[0] for i, w in enumerate(array)])

    baseline = np.stack([normalize_window(w) for w in clean])
    original_ranks = displacement_ranks(baseline)
    original_masks = paired_draw(baseline)
    valid = np.isfinite(patches(clean)).all(-1)
    rows = []
    for name, image in alternatives.items():
        centered = np.stack([normalize_window(w) for w in image])
        ranks, masks = displacement_ranks(centered), paired_draw(centered)
        for i, (rank, mask) in enumerate(zip(ranks, masks)):
            have = valid[i]
            if have.sum() < 2:
                continue
            rows.append(dict(source_id=meta.source_id.iloc[i], sequence_id=meta.sequence_id.iloc[i],
                             start_seconds=meta.start_seconds.iloc[i], perturbation=name,
                             observed_tokens=int(have.sum()), rank_correlation=spearmanr(rank[have], original_ranks[i, have]).statistic,
                             same_hidden_fraction=np.count_nonzero(mask & original_masks[i]) / 64))
    evidence = args.out
    evidence.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(evidence / "camera_sensitivity.csv", index=False)
    group = table.groupby(["source_id", "perturbation"])[["rank_correlation", "same_hidden_fraction"]].mean().groupby("perturbation").mean()
    record = dict(scope="simulated in-plane camera transformations, fixed measured support, no new evaluation mask",
                  normal_sources=meta.source_id.nunique(), windows=len(meta), seeds="42 + sorted window index, same seed for each paired input", allowlist=JOINTS,
                  input_sha256=file_sha256(args.accepted), table_sha256=file_sha256(evidence / "camera_sensitivity.csv"),
                  equal_source_means=group.reset_index().to_dict("records"))
    (evidence / "camera_sensitivity.json").write_text(json.dumps(record, indent=2) + "\n")
    print(group.to_string())


if __name__ == "__main__":
    main()
