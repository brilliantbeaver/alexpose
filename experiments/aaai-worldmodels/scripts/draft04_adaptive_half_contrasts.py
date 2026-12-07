"""Additional paired comparisons for the already specified 50:50 forecast."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from worldmodels.data import sha256_file


def paired_half(groups):
    """Compute gains on groups and the change expected from a convex mixture."""
    rows = []
    for panel, frame in groups.groupby("panel", sort=False):
        draws = np.random.default_rng(271129).integers(len(frame), size=(10000,len(frame)))
        for reference in ["persistence", "posture", "constant"]:
            gain = (frame[reference] - frame.half).to_numpy()
            bounds = np.quantile(gain[draws].mean(axis=1), [.025,.975]) if len(frame)>=5 else (np.nan,np.nan)
            rows.append(dict(panel=panel, reference=reference, groups=len(frame), wins=int((gain>0).sum()),
                             half_mse=frame.half.mean(), reference_mse=frame[reference].mean(),
                             gain=gain.mean(), lower95=bounds[0], upper95=bounds[1],
                             midpoint_loss_discount=((frame.persistence+frame.posture)/2-frame.half).mean()))
    return pd.DataFrame(rows)


def execute():
    out = PROJECT / "artifacts/draft04_adaptive"
    path = out / "adaptive_groups.csv"
    expected = json.loads((out / "adaptive_manifest.json").read_text())["hashes"][str(path.relative_to(PROJECT))]
    if sha256_file(path) != expected:
        raise ValueError("Group errors differ from the completed analysis")
    results = paired_half(pd.read_csv(path))
    dest = out / "adaptive_half_contrasts.csv"
    results.to_csv(dest, index=False)
    receipt = dict(identity="medwm-prefix-mixture-half-contrasts-v1", status="additional descriptive contrasts after primary inspection",
                   input_sha256=expected, script_sha256=sha256_file(__file__), result_sha256=sha256_file(dest),
                   interpretation="The half blend was fixed before the adaptive outcome was inspected. These paired comparisons were added afterward. The midpoint loss discount equals one quarter of the weighted squared distance between the persistence and full predictions.")
    (out / "adaptive_half_manifest.json").write_text(json.dumps(receipt, indent=2)+"\n")
    return results


if __name__ == "__main__":
    table = execute()
    print(table[table.panel.isin(["seven other contexts","four focal conditions"])].to_string(index=False))
