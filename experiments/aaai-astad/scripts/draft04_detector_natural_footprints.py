"""Compare natural gap durations and full joint footprints with the eight-sample challenge."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from aaai_gait.data import JOINTS, file_sha256
from aaai_gait.draft04_detector_windows import EXPERIMENT, SIDES, materialize


def run(accepted, roles_path, output):
    windows,meta=materialize(accepted)
    roles=pd.read_csv(roles_path).set_index("source_id")
    belongs={s:{f for f in range(4) if roles.loc[s,f"role_fold_{f}"]=="train"}
             for s in sorted(set(meta.source_id))}
    rows=[]
    eligible=set()
    anchors=[JOINTS.index(j) for j in (11,12,23,24)]
    for w,r in zip(windows,meta.itertuples()):
        if not belongs[r.source_id]:
            continue
        eligible.add(r.source_id)
        present=np.isfinite(w.coordinates()).all(axis=2)
        for side,joints in SIDES.items():
            slots=[JOINTS.index(j) for j in joints]
            remainder=sorted(set(range(16))-set(slots))
            four_absent=~present[:,slots].any(axis=1)
            cases={"four_distal_absent":four_absent,
                   "four_distal_absent_with_torso_anchors_visible":four_absent & present[:,anchors].all(axis=1),
                   "exact_four_of_sixteen_absent":four_absent & present[:,remainder].all(axis=1)}
            for label,mask in cases.items():
                changes=np.diff(np.r_[False,mask,False].astype(int))
                starts,ends=np.flatnonzero(changes==1),np.flatnonzero(changes==-1)
                for start,end in zip(starts,ends):
                    rows.append(dict(source_id=r.source_id,sequence_id=r.sequence_id,start_sample=r.start_sample,
                                     side=side,footprint=label,gap_start=int(start),samples=int(end-start)))
    ledger=pd.DataFrame(rows)
    summaries=[]
    for fold in ("unique_fit_sources",0,1,2,3):
        source_ids=eligible if isinstance(fold,str) else {s for s in eligible if fold in belongs[s]}
        subset=ledger[ledger.source_id.isin(source_ids)]
        for side in SIDES:
            for label in ("four_distal_absent","four_distal_absent_with_torso_anchors_visible","exact_four_of_sixteen_absent"):
                data=subset[subset.side.eq(side)&subset.footprint.eq(label)]
                summaries.append(dict(fold=fold,normal_sources=len(source_ids),side=side,footprint=label,runs=len(data),
                    source_ids_with_run=int(data.source_id.nunique()),median_samples=float(data.samples.median()) if len(data) else None,
                    eight_samples=int(data.samples.eq(8).sum()),at_least_eight_samples=int(data.samples.ge(8).sum())))
    out=output/"natural_footprints.json"
    output.mkdir(parents=True,exist_ok=True)
    ledger.to_csv(output/"natural_footprint_rows.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    out.write_text(json.dumps(dict(accepted_sha256=file_sha256(accepted),roles_sha256=file_sha256(roles_path),
        code_sha256=file_sha256(Path(__file__)),rows_sha256=file_sha256(output/"natural_footprint_rows.csv.gz"),
        definition="Contiguous runs in clean fitting-normal windows on the 15 Hz normalized coordinate grid. Runs terminate at window boundaries. The exact match requires all other twelve joints to be visible, so losses of a torso reference are excluded. No coordinates are available as answers in a natural gap.",
        fixed_artificial_gap=dict(samples=8,joints=4),summaries=summaries),indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("accepted",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--roles",type=Path,default=EXPERIMENT/"docs/draft04/evidence/detection/final_catalog_roles.csv")
    a=p.parse_args()
    run(a.accepted,a.roles,a.output)
