"""Build and execute the external operating-point tutorial."""
from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
cells = [
    md("""# Can a cutoff travel with a movement score?

Imagine ranking participants by how little their observed lower limbs move. The ranking asks who moves less within a dataset. A cutoff asks whether a particular numerical value has the same meaning in a second population. This notebook tests both questions with the earlier full-frame measurements. The boxed-pose displacement model in notebooks 27–29 belongs to a different experiment.

Run from this experiment directory with Python 3.12. The inputs are two published score tables and the current recording-group ledger. No video downloads or model training are needed."""),
    code("""from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from scripts.draft04_threshold import run, grouped_reference_sensitivity

root = Path.cwd()
old = root / "docs/draft03"
internal = pd.read_csv(old / "source_anomaly_scores.csv").query("label == 'normal'")
external = pd.read_csv(old / "participant_scores.csv")
print(f"{len(internal)} normal GAVD uploads define the calibration sample.")
display(external.groupby("label").size().rename("External coded participants"))"""),
    md("""## Choose the cutoff using GAVD

The observed prefix contains 16 frames sampled at a nominal 10 Hz. For each leg the earlier study averaged the magnitudes of available adjacent landmark displacements divided by their measured time gaps. The score uses projected torso lengths per second and averages the two legs equally. Repeated windows contribute to a recording summary. We use the third-smallest normal GAVD value, as specified in the exploratory protocol, and flag a participant only if their value falls strictly below it. The separate future-movement comparison is the error of holding the previous pose and uses squared torso lengths."""),
    code("""cutoff = internal.prefix_motion.nsmallest(3).max()
print(f"Prefix cutoff: {cutoff:.4f} projected torso lengths per second.")
print(f"External minimum: {external.prefix_motion.min():.4f}.")
rates, ranks = run()
display(rates.round(4))"""),
    md("""## Compare ranks and decisions

AUROC gives half credit for a tie between two differently annotated participants. Lower movement has the predefined abnormality direction. We compare rules on the same participants, resampling normal, osteoarthritis and Parkinson's groups separately in 5,000 bootstrap replicates. The flag-rate intervals in the table are exact two-sided binomial intervals conditional on the GAVD cutoff. They do not incorporate uncertainty in the cutoff or variation among sites."""),
    code("""case = external.label.ne("normal")
for name, field in [("auc_prefix", "prefix_motion"), ("auc_future", "persistence_mse")]:
    value = roc_auc_score(case, -external[field])
    np.testing.assert_allclose(value, ranks[name])
    print(f"{field}: AUROC {value:.3f}")
print(f"Paired difference: {ranks['difference']:.3f}, interval {np.round(ranks['interval'], 3)}")
pd.testing.assert_frame_equal(rates, pd.read_csv(root/"docs/draft04/threshold_rates.csv"),
                              check_exact=False, atol=1e-12, rtol=1e-12)"""),
    md("""## Change the unit of calibration

The updated recording map links three of the 29 older normal uploads. Give each of the 27 resulting groups one contribution by averaging within group, then repeat the third-order-statistic rule. The primary analysis retains its original 29-upload calibration. This change examines how a particular choice depends on repeated footage or related recordings."""),
    code("""grouped = grouped_reference_sensitivity()
display(grouped.round(4))
pd.testing.assert_frame_equal(grouped, pd.read_csv(root/"docs/draft04/threshold_group_sensitivity.csv"),
                              check_exact=False, atol=1e-12, rtol=1e-12)"""),
    md("""The prefix threshold flags no external participants under either grouping. Its AUROC of 0.779 arises because the external values still have a meaningful ordering within that dataset. The future-movement threshold flags two Parkinson's participants only after regrouping. The normal flag-rate interval extends to 12.8%, so the observed zero count does not demonstrate a population rate of zero. Neither the rank nor this illustrative cutoff identifies a clinically appropriate action.""")
]
if __name__ == "__main__":
    book = nb.v4.new_notebook(cells=cells,metadata={"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}})
    NotebookClient(book,timeout=120,resources={"metadata":{"path":str(ROOT)}}).execute()
    nb.write(book,ROOT/"30_threshold_transport.ipynb")
