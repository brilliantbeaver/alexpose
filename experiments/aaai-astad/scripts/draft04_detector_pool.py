"""Sensitivity to combining sequences from copied uploads before the nonlinear distance."""
import argparse
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

from aaai_gait.data import file_sha256
from aaai_gait.draft04_detector import endpoint_metrics, fit_distance, recording_scores, score_challenge
from aaai_gait.draft04_detector_windows import EXPERIMENT, materialize


def pool(accepted,run,models,published):
    tick=time.perf_counter()
    freeze=json.loads((run.parent/"freeze.json").read_text())
    rolepath=EXPERIMENT/freeze["config"]["role_table"]
    if file_sha256(accepted)!=freeze["accepted_rows_sha256"] or file_sha256(rolepath)!=freeze["code_sha256"][str(rolepath.relative_to(EXPERIMENT))]:
        raise ValueError("Wrong observation table or role registry for this sensitivity")
    roles=pd.read_csv(rolepath)
    seed=int(run.name.split("_")[-1])
    sc=pd.read_csv(run/"scenario_scores.csv")
    # This sensitivity concerns the original missing leg and its movement distance only.
    sc=sc[sc.challenge.eq("leg") & ~sc.method.eq("view_missingness")].copy()
    windows,meta=materialize(accepted)
    observed_roles=roles[roles.source_id.isin(sc.source_id)]
    sizes=observed_roles.groupby("recording_id").size()
    shared=observed_roles[observed_roles.recording_id.isin(sizes[sizes>1].index)].copy()
    canonical=shared.groupby("recording_id").source_id.min()
    out=published/"sequence_pooling"
    out.mkdir(exist_ok=True,parents=True)
    fixed=json.loads((run/"run.json").read_text())["model_sha256"]
    records=[]
    if not shared.empty:
        clean=np.stack([w.coordinates() for w in windows])
        new=[]
        for fold, members in shared.groupby("outer_fold"):
            fit=roles[roles[f"role_fold_{fold}"].eq("train") & roles.source_id.isin(meta.source_id)].source_id
            # The main fit receipt records the exact normals with finite clean descriptors.
            fit_audit=json.loads((run/f"movement_fit_{fold}.json").read_text())
            if not set(fit_audit["fit_sources"]).issubset(fit):
                raise ValueError("Main movement fit used an incompatible training role")
            distance=fit_distance(clean,meta,fit_audit["fit_sources"])
            np.testing.assert_allclose(distance.covariance.covariance_,np.asarray(fit_audit["covariance"]),rtol=1e-12,atol=1e-12)
            key=f"seed_{seed}_fold_{fold}.joblib"
            if file_sha256(models/key)!=fixed[key]:
                raise ValueError("Checkpoint changed")
            b=joblib.load(models/key)
            sel=meta.source_id.isin(members.source_id)
            groupmeta=meta[sel].copy()
            groupmeta["original_upload"]=groupmeta.source_id
            groupmeta["recording_id"]=groupmeta.source_id.map(members.set_index("source_id").recording_id)
            groupmeta["source_id"]=groupmeta.recording_id.map(canonical)
            for rid,g in groupmeta.groupby("recording_id"):
                records.append(dict(recording_id=rid,uploads=g.original_upload.nunique(),sequences=g.sequence_id.nunique(),windows=len(g)))
            # Each annotated sequence retains its own ID. All sequences of the combined
            # recording receive equal weight before the fitted distance is applied.
            scores,_=score_challenge([w for w,k in zip(windows,sel) if k],groupmeta.reset_index(drop=True),distance,b)
            new.append(scores)
        sc=pd.concat([sc[~sc.source_id.isin(shared.source_id)],*new],ignore_index=True)
    rec=recording_scores(sc,roles)
    rec.to_csv(out/"recording_scores.csv",index=False)
    estimates=[]
    for endpoint in ("focal","broad","parkinsons","stroke","cerebral palsy","myopathic"):
        met,ints=endpoint_metrics(rec,endpoint)
        estimates.append(dict(endpoint=endpoint,normals=met["normals"],abnormal=met["abnormal"],status=met["status"],
                              methods=met.get("metrics",{}),paired=ints))
    (out/"summary.json").write_text(json.dumps(dict(analysis="post-review sensitivity; unchanged prespecified primary",
        identity=freeze["identity"],seed=seed,copy_groups=records,results=estimates,
        source_scenarios_sha256=file_sha256(run/"scenario_scores.csv"), implementation_sha256=file_sha256(Path(__file__)),
        output_recordings_sha256=file_sha256(out/"recording_scores.csv"),runtime_seconds=time.perf_counter()-tick),indent=2)+"\n")
    print("Pooled",len(records),"copy groups",out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("accepted","run","models","published"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    pool(a.accepted,a.run,a.models,a.published)
