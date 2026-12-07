"""Build reader-facing summaries from one completed detector run."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from aaai_gait.data import file_sha256
from aaai_gait.draft04_detector_windows import EXPERIMENT
from aaai_gait.iteration_scoring import FOCAL


def report(run, output):
    receipt=json.loads((run/"run.json").read_text())
    for n, digest in receipt["outputs"].items():
        if file_sha256(run/n)!=digest:
            raise ValueError(f"Changed source result {n}")
    output.mkdir(parents=True,exist_ok=True)
    records=pd.read_csv(run/"recording_scores.csv")
    sc=records[(records.challenge=="leg") & records.support.fillna(False)]
    focal=sc[sc.categories.map(lambda c: bool(set(c.split("|")) & set(FOCAL)))]
    wide=focal.pivot(index=["outer_fold","recording_id","binary_label","categories"],columns="method",values="score").reset_index()
    examples=[]
    for fold,g in wide.groupby("outer_fold"):
        n=g[g.binary_label==0]; a=g[g.binary_label==1]
        for pa in a.itertuples():
            for pn in n.itertuples():
                before=np.sign(pa.visible-pn.visible)
                after=np.sign(pa.both_A-pn.both_A)
                if before!=after:
                    examples.append(dict(fold=fold,abnormal=pa.recording_id,normal=pn.recording_id,
                          condition=pa.categories,visible_normal=pn.visible,visible_abnormal=pa.visible,
                          repaired_normal=pn.both_A,repaired_abnormal=pa.both_A,gain=float((after-before)/2)))
    pd.DataFrame(examples,columns=["fold","abnormal","normal","condition","visible_normal","visible_abnormal",
                 "repaired_normal","repaired_abnormal","gain"]).to_csv(output/"changed_pairs.csv",index=False)
    gaps=pd.read_csv(run/"natural_gaps.csv")
    # A fitting source can occur in multiple outer folds; its clean window schedule is identical.
    g=gaps.drop_duplicates(["source_id","side","samples","missing_joint_bits","runs"])
    summary=[]
    for side,part in g.groupby("side"):
        all_distal=part.missing_joint_bits.eq(15)
        matching=all_distal & part.samples.eq(8)
        all_n=int(part.runs.sum())
        summary.append(dict(side=side,natural_runs=all_n,all_four_missing=int(part.loc[all_distal,"runs"].sum()),
                            exactly_eight_samples_all_four=int(part.loc[matching,"runs"].sum()),
                            eight_or_more_samples_all_four=int(part.loc[all_distal & part.samples.ge(8),"runs"].sum()),
                            fitting_recordings_with_gap=part.source_id.nunique()))
    pd.DataFrame(summary).to_csv(output/"natural_gap_summary.csv",index=False)
    metrics=json.loads((run/"metrics.json").read_text())
    entries=[]
    for s in metrics:
        if s["status"]!="complete":
            identity={k:s[k] for k in ("challenge","endpoint","stratum","score","status","supported_folds","normals","abnormal")}
            available=pd.DataFrame(s["folds"])
            if available.empty:
                entries.append(identity)
            else:
                for method, fold_rows in available.groupby("method"):
                    entries.append(identity | dict(method=method,
                        available_fold_auroc=np.average(fold_rows.auroc,weights=fold_rows.pairs),
                        available_fold_average_precision=fold_rows.average_precision.mean()))
            continue
        for m,vals in s["metrics"].items():
            entries.append({k:s[k] for k in ("challenge","endpoint","stratum","score","status","supported_folds","normals","abnormal","prevalence")} |
                           {"method":m,"auroc":vals["auroc"],"average_precision":vals["average_precision"]})
    pd.DataFrame(entries).to_csv(output/"all_ranking_metrics.csv",index=False)
    (output/"run.json").write_bytes((run/"run.json").read_bytes())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    report(args.run,args.output)
