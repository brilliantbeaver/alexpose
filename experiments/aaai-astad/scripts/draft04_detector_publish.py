"""Publish audited compact outputs while keeping large scenario rows local."""
import argparse
import json
from pathlib import Path
import pandas as pd
import platform
import sklearn
from aaai_gait.data import file_sha256

from draft04_detector_report import report
from draft04_detector_counts import counts


def publish(run, public):
    output=public/run.name
    report(run,output)
    for name in ("recording_scores.csv","paired_intervals.csv","fit_status.json","influence.csv",
                 "coverage.csv","excursion_asymmetry.csv","equal_condition_mean.json"):
        (output/name).write_bytes((run/name).read_bytes())
    freeze=json.loads((run.parent/"freeze.json").read_text())
    # Keep distinct recordings as the unit for descriptive excursion shifts, too.
    role_inputs=([freeze["config"]["role_table"]] if "role_table" in freeze["config"] else [n for n in freeze["code_sha256"] if n.endswith("/reviewed_catalog_roles.csv")])
    if role_inputs:
        root=Path(__file__).resolve().parents[1]
        roles=pd.read_csv(root/role_inputs[0])[["source_id","recording_id","categories"]]
        shifts=pd.read_csv(run/"descriptor_changes.csv")
        shifts=shifts[shifts.challenge.eq("leg")].merge(roles,on="source_id",validate="many_to_one")
        cells=shifts.groupby(["recording_id","categories","descriptor","method","source_id"]).change_from_visible.mean()
        recordings=cells.groupby(["recording_id","categories","descriptor","method"]).mean()
        recordings.groupby(["categories","descriptor","method"]).agg(["count","mean","median"]).to_csv(output/"excursion_asymmetry.csv")
    metrics=json.loads((run/"metrics.json").read_text())
    rows=[m for m in metrics if m["stratum"]=="all" and m["challenge"]=="leg" and m["score"]=="score"]
    (output/"metrics.json").write_text(json.dumps(rows,indent=2)+"\n")
    counts(run,output)
    for name in ("role_coverage.csv","freeze.json"):
        (public/name).write_bytes((run.parent/name).read_bytes())
    receipt=dict(python=platform.python_version(),scikit_learn=sklearn.__version__,pandas=pd.__version__,
                 detector_run=file_sha256(run/"run.json"),freeze_sha256=file_sha256(public/"freeze.json"),
                 writer_sha256={n:file_sha256(Path(__file__).with_name(n)) for n in (
                     "draft04_detector_publish.py","draft04_detector_report.py","draft04_detector_counts.py")},
                 public_sha256={p.name:file_sha256(p) for p in sorted(output.iterdir())
                                if p.is_file() and p.name!="publication.json"})
    (output/"publication.json").write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    publish(a.run,a.output)
