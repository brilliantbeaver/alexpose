"""Build and execute notebook 27 from the verified cohort on the current interpreter."""
from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient

PROJECT = Path(__file__).resolve().parents[1]
md = nb.v4.new_markdown_cell
code = nb.v4.new_code_cell

cells = [
    md("""# Does the direction of recent leg motion improve the forecast?

A knee can pass through a similar position while moving forward or backward. Does knowing which way the leg was moving help us forecast the next part of the video? We compare estimates on the same future observations from the same held-out recordings. We also reverse the signed motion in one model to see how much its predictions depend on direction. This notebook refits all 15 ridge models and reproduces the saved recording-level results."""),
    code("""from pathlib import Path
import json
import numpy as np
import pandas as pd
from IPython.display import display
from threadpoolctl import threadpool_limits
from worldmodels.data import LABELS, sha256_file
from worldmodels.draft04_direction import motion_state, feature_sets, run

project = Path.cwd()
coverage = project / "artifacts/draft04_coverage"
results = project / "artifacts/draft04_forecast"
receipt = json.loads((results / "result_manifest.json").read_text())
for path, expected in receipt["sha256"].items():
    assert sha256_file(project / path) == expected, path
meta = pd.read_csv(coverage / "windows.csv", keep_default_na=False)
with np.load(coverage / "windows.npz", allow_pickle=False) as archive:
    x, valid, times = archive["x"], archive["valid"], archive["times"]
focal = meta[meta.label.isin(LABELS)]
display(focal.groupby("label").agg(windows=("window_id","size"),
    sequences=("sequence_id","nunique"), uploads=("source_id","nunique"),
    groups=("group_id","nunique")))"""),
    md("""## What information is available at prediction time?

Every model sees only the 16-sample prefix. Each leg has four landmarks in the image plane: the knee, ankle, heel and forefoot. Coordinates are measured relative to the pelvis in units of the prefix torso length. For each joint we take the most recent visible position. We estimate a separate horizontal and vertical slope by fitting a straight line to available coordinates at their measured times in the last six samples. At least two observations are needed for a slope. Visibility, time since the last observation and the observation count help distinguish missing motion from an observed stationary leg.

The example below uses the first focal window in the supplied order. The three slope columns show how we preserve the amount of movement when we remove or reverse its sign."""),
    code("""row = focal.index[0]
posture, slopes, anchors, known = motion_state(
    x[row:row+1, :16], valid[row:row+1, :16], times[row:row+1, :16])
features = feature_sets(posture, slopes)
names = ["left knee", "left ankle", "left heel", "left forefoot",
         "right knee", "right ankle", "right heel", "right forefoot"]
display(pd.DataFrame({
    "landmark": names, "observed in prefix": known[0],
    "signed horizontal slope": slopes[0, ::2],
    "unsigned horizontal slope": abs(slopes[0, ::2]),
    "reversed horizontal slope": -slopes[0, ::2],
}).round(3))
print("Slope units are projected torso lengths per second.")"""),
    md("""## How are the comparisons paired?

Persistence holds the most recent pose. Three separate ridge regressions predict future displacement from current posture and measurement support, then from the same information plus unsigned slopes, and finally with signed slopes added. All use the same penalty. A fourth prediction reverses both components of every joint slope in the fitted directional model and keeps all other inputs fixed.

We preserve the five recording-group folds. In each fold only normal training groups can contribute to scaling or fitting. The primary comparison uses the first eight future samples, covering about 0.8 seconds. The shorter comparison covers the first four samples. Every method scores the same visible coordinates in each window. We average within each leg, across legs, within sequences and then within recording groups. Each recording group has equal weight in its annotation stratum."""),
    code("""with threadpool_limits(limits=1):
    by_group, paired, folds = run(x, valid, times, meta)
pd.testing.assert_frame_equal(by_group, pd.read_csv(results / "recording_errors.csv"))
pd.testing.assert_frame_equal(paired, pd.read_csv(results / "paired_contrasts.csv"))
assert folds == json.loads((results / "fit_membership.json").read_text())
for fold in folds:
    assert not set(fold["train_groups"]) & set(fold["test_groups"])
display(pd.DataFrame([{"fold": f["fold"], "normal training groups": len(f["train_groups"]),
    "focal test groups": len(f["test_groups"]), "training windows": f["training_windows"]}
    for f in folds]))"""),
    md("""## Does knowing the sign improve forecasting?

The difference below subtracts the directional model's error from the reference error. Positive values favor the directional model. The primary reference already sees the horizontal and vertical slope magnitudes. The percentile limits resample entire recording groups together across methods and condition on the fitted models."""),
    code("""normal = paired[paired.label.eq("normal")].copy()
cols = ["reference_mse", "directional_mse", "gain", "lower95", "upper95"]
normal[cols] *= 1000
display(normal.drop(columns="label").round(2))
print("Errors and gains are in thousandths of a squared projected torso length.")"""),
    md("""At eight samples the signed model improves on persistence, but its average error is close to that of the unsigned model. The interval for the primary comparison includes both improvement and deterioration. Reversing signed slopes in the fitted model produces a much larger error. These contrasts answer different questions. The reversal shows what the fitted model relies on. The comparison to a separately trained unsigned model tests whether that reliance improves prediction.

## How does the comparison change across gait annotations?

We apply the same normal-trained folds to each focal annotation. Some related recordings contribute sequences to multiple annotation panels. These comparisons are descriptive. Camera direction, assistance, detector behavior and differences in movement range can affect the observed trajectories."""),
    code("""transfer = paired.query("horizon == 8 and reference == 'unsigned'").copy()
transfer[cols] *= 1000
display(transfer[["label", "recordings", "directional_wins", *cols]].round(2))"""),
    md("""A source recording can contain several clips, and related uploads can show the same participant. Grouping reduces a known dependence but does not identify everyone who appears in the videos. The analysis tests short forecasts of visible body positions. It provides no measured gait events, neurological reference signal or clinical outcome. The protocol, fitting memberships, recording errors and paired contrasts are available in `artifacts/draft04_forecast`."""),
]

if __name__ == "__main__":
    book = nb.v4.new_notebook(cells=cells, metadata={"kernelspec": {
        "name": "python3", "display_name": "Python 3", "language": "python"}})
    NotebookClient(book, timeout=300, resources={"metadata": {"path": str(PROJECT)}}).execute()
    nb.write(book, PROJECT / "27_motion_direction_forecasting.ipynb")
