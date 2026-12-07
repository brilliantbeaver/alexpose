"""Build and execute the prospective-use demonstration and complete paired replay."""
from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient

PROJECT = Path(__file__).resolve().parents[1]
md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell

cells = [
md("""# Can a forecast of the observed past help predict the next step?

A model trained on normal walking sometimes moves a leg too far when applied to another recording context. A simple response is to use half the displacement it predicts. An alternative is to estimate an adjustment from each video window. Does this improve the next eight-sample forecast?

This notebook checks a learned transition on an earlier part of the same window, estimates how much of its proposed movement to retain, and applies that weight once to the unseen future. It repeats the complete group-held-out evaluation across all twelve annotations."""),
code("""from pathlib import Path
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from IPython.display import display
from worldmodels.data import sha256_file
from worldmodels.draft04_adaptive import run, summarize
from scripts.draft04_adaptive_half_contrasts import paired_half

project = Path.cwd()
inputs = project / "artifacts/draft04_coverage"
out = project / "artifacts/draft04_adaptive"
manifest = json.loads((out / "adaptive_manifest.json").read_text())
for name, expected in manifest["hashes"].items():
    assert sha256_file(project / name) == expected, name
receipt = json.loads((inputs / "cohort_identity.json").read_text())
for name in ["windows.csv", "windows.npz"]:
    assert sha256_file(inputs / name) == receipt["outputs"][name]
meta = pd.read_csv(inputs / "windows.csv", keep_default_na=False)
with np.load(inputs / "windows.npz", allow_pickle=False) as z:
    xy, valid = z["x"], z["valid"]
print(f"Loaded {len(xy):,} windows. Each has {xy.shape[1]} samples.")"""),
md("""## Three blocks give the check a time boundary

The first eight samples supply a posture. We use the model to predict leg movement through the next eight samples, which we have already observed when making the final forecast. If the predicted movement overshoots the observed movement, the fitted weight can fall below one. We restrict the weight to the interval from zero to one, so it can damp the displacement without changing its sign. We use 0.5 when too few coordinates are visible or the predicted movement is negligible.

We then forecast the final eight samples from the middle block. The rule estimates the weight independently in each window. It uses the scale measured over the complete 16-sample prefix. Consequently, the check on the first two blocks is retrospective. The final eight samples supply only outcome measurements.

An inner training benchmark estimates one constant using out-of-group predictions on normal training recordings. The fixed half needs no such estimation. Each trained model sees normal recordings outside its test fold. Forecast errors use the same measured targets across all five approaches."""),
code("""with threadpool_limits(limits=1):
    windows, fits = run(xy, valid, meta)
summary, groups = summarize(windows)
pd.testing.assert_frame_equal(windows.reset_index(drop=True),
    pd.read_csv(out / "adaptive_windows.csv"), check_dtype=False)
pd.testing.assert_frame_equal(summary, pd.read_csv(out / "adaptive_results.csv"), check_dtype=False)
assert fits == manifest["fits"]
for fit in fits:
    assert set(fit["training_groups"]).isdisjoint(fit["test_groups"])
    inner = [g for partition in fit["inner_validation_groups"] for g in partition]
    assert sorted(inner) == sorted(fit["training_groups"])
display(pd.DataFrame({"fold": [f["fold"] for f in fits],
    "normal training groups": [len(f["training_groups"]) for f in fits],
    "constant from normal training": [f["inner_constant"] for f in fits]}).round(3))
print(f"Scored {len(windows):,} windows from {windows.group_id.nunique()} recording groups.")"""),
md("""## How do the comparisons vary across contexts?

The table gives the result for every prespecified panel. The seven other annotation contexts form the primary panel. Each error is a mean squared displacement in projected torso-length units, multiplied by 1,000 for readability. Positive gain means that the adaptive weight produced lower error than the fixed half. The uncertainty intervals resample recording groups equally, and leave the fitted models fixed. A record can contribute to more than one annotation panel."""),
code("""selected = summary[summary.reference.eq("half")].copy()
selected[["gain","lower95","upper95","adaptive_mse","reference_mse"]] *= 1000
display(selected[["panel","windows","groups","adaptive_mse","reference_mse","gain",
    "lower95","upper95","wins","mean_weight","fraction_fallback"]].round(3))"""),
md("""## How much does the fixed half achieve?

This additional comparison uses the half blend specified before the adaptive results were known. The group intervals below were added after inspecting the primary analysis. The forecast halfway between two predictions can have lower squared error than both of them. For any fixed target, the half blend's loss equals the average of the two component losses minus one quarter of their squared disagreement. That identity explains why a gain over either endpoint alone need not establish an advantage for a more complex adaptive rule."""),
code("""half = paired_half(groups)
pd.testing.assert_frame_equal(half, pd.read_csv(out / "adaptive_half_contrasts.csv"))
show = half[half.panel.isin(["all", "normal", "four focal conditions", "seven other contexts"])].copy()
show[["gain","lower95","upper95"]] *= 1000
display(show[["panel","reference","groups","wins","gain","lower95","upper95"]].round(2))"""),
md("""## How often does the rule choose an endpoint?

A zero weight repeats the current pose. A weight of one follows the entire predicted displacement. An interior weight changes its magnitude. We average each of the following fractions within sequence, upload and recording group, and then across groups. This gives a short recording the same weight as a long recording. The fallback also uses an interior weight."""),
code("""display(selected[selected.panel.isin(["all","normal","four focal conditions","seven other contexts"])][
    ["panel","mean_weight","fraction_zero","fraction_one","fraction_fallback"]].round(3))
display(groups[groups.panel.eq("all")][["group_id","persistence","posture","half","constant",
    "adaptive","weight"]].head(8).round(4))
print("Full recording table: artifacts/draft04_adaptive/adaptive_groups.csv")"""),
md("""The adaptive and fixed half blends give similar mean error in the seven other contexts. Comparing the adaptive rule only with persistence or the full predicted displacement would obscure that finding. The rule uses video observations, with no neurological state or patient-level outcome available for validation. All model fits, weights and recording-level errors can be reproduced from the prepared cohort.""")
]

if __name__ == "__main__":
    book = nb.v4.new_notebook(cells=cells, metadata={"kernelspec":{
        "name":"python3", "display_name":"Python 3", "language":"python"}})
    NotebookClient(book, timeout=300, resources={"metadata":{"path":str(PROJECT)}}).execute()
    nb.write(book, PROJECT / "29_adaptive_posture_forecasting.ipynb")
