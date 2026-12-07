"""Paired detector sensitivity with disjoint decoded-time intervals across each upload."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

from aaai_gait.data import file_sha256
from aaai_gait.draft04_detector import endpoint_metrics,fit_distance,recording_scores,score_challenge
from aaai_gait.draft04_detector_windows import EXPERIMENT,materialize
from draft04_detector_full_contract import check, MODEL_ROOT, RECEIPT
from draft04_detector_sequence_support import compute,endpoint_census

ROLES=EXPERIMENT/"docs/draft04/evidence/detection/final_catalog_roles.csv"
KEY=["source_id","sequence_id","start_sample"]
METHODS=("visible","interpolation","own_A","both_A","both_X","clean")


def freeze(accepted,schedule,out):
    check(MODEL_ROOT)
    _,meta=materialize(accepted)
    source=pd.read_csv(schedule)
    ordered=source.sort_values(["source_id","start_seconds","sequence_id","start_sample"])
    if ordered.duplicated(KEY).any() or ordered.keep_source_clock_disjoint.dtype!=bool:
        raise ValueError("Invalid key or keep type")
    times=meta.merge(ordered[KEY+["start_seconds"]],on=KEY,validate="one_to_one")
    if len(ordered)!=len(times) or len(times)!=len(meta):
        raise ValueError("Every scheduled raw window needs exactly one keep decision")
    np.testing.assert_allclose(times.start_seconds_x,times.start_seconds_y,rtol=0,atol=1e-8)
    for _,g in ordered.groupby("source_id"):
        end=-np.inf
        for w in g.itertuples():
            want=w.start_seconds+1e-7>=end
            if want!=w.keep_source_clock_disjoint or abs(w.end_seconds_exclusive-w.start_seconds-32/15)>1e-8:
                raise ValueError("Keep decisions must follow the prespecified chronological rule")
            if want:
                end=w.end_seconds_exclusive
    removed=ordered[~ordered.keep_source_clock_disjoint]
    roles=pd.read_csv(ROLES)
    fit_sources=set(roles.loc[roles[[f"role_fold_{f}" for f in range(4)]].eq("train").any(axis=1),"source_id"])
    if fit_sources.intersection(removed.source_id):
        raise ValueError("A normal fitting upload lost a window. A separately refitted protocol would be needed.")
    out.mkdir(parents=True,exist_ok=True)
    dest=out/"window_schedule.csv.gz"
    path=out/"design.json"
    recorded=dict(accepted_sha256=file_sha256(accepted),original_schedule_sha256=file_sha256(schedule),
                  role_sha256=file_sha256(ROLES),normal_model_contract_sha256=file_sha256(RECEIPT),
                  checked_fitting_uploads_losing_windows=0,
                  total=len(ordered),kept=int(ordered.keep_source_clock_disjoint.sum()),
                  affected_sources=sorted(set(removed.source_id)),code_sha256=file_sha256(Path(__file__)),
                  support_code_sha256=file_sha256(EXPERIMENT/"scripts/draft04_detector_sequence_support.py"),
                  rule="Per upload, order by start_seconds,sequence_id,start_sample. Retain earliest [start,start+32/15) then any next start >= prior kept end with tolerance 1e-7 seconds. Simultaneously remove later overlapping windows.")
    if path.exists():
        old=json.loads(path.read_text())
        if old["design"]!=recorded or file_sha256(dest)!=old["keep_list_sha256"]:
            raise ValueError("Changed strict schedule or code under an existing frozen identity")
        return
    ordered.to_csv(dest,index=False,compression={"method":"gzip","mtime":0})
    with path.open("x") as f:
        json.dump(dict(frozen_utc=datetime.now(timezone.utc).isoformat(),keep_list_sha256=file_sha256(dest),
                       design=recorded),f,indent=2)
        f.write("\n")


def estimate(accepted,parent,design,models,out):
    begin=time.perf_counter()
    check(models)
    pinned=json.loads((design/"design.json").read_text())
    keep_file=design/"window_schedule.csv.gz"
    seed=int(parent.name.split("_")[-1])
    if file_sha256(accepted)!=pinned["design"]["accepted_sha256"] or file_sha256(keep_file)!=pinned["keep_list_sha256"]:
        raise ValueError("Changed accepted observations or frozen list")
    base=json.loads((parent.parent/"freeze.json").read_text())
    if base["accepted_rows_sha256"]!=file_sha256(accepted) or base["config"].get("role_table")!=str(ROLES.relative_to(EXPERIMENT)):
        raise ValueError("Parent score schedule and strict shadow do not correspond")
    original=pd.read_csv(parent/"scenario_scores.csv")
    sc=original[original.challenge.eq("leg") & original.method.isin(METHODS)]
    windows,meta=materialize(accepted)
    flags=pd.read_csv(keep_file)[KEY+["keep_source_clock_disjoint"]]
    kept=meta.merge(flags,on=KEY,validate="one_to_one").keep_source_clock_disjoint.to_numpy()
    roles=pd.read_csv(ROLES)
    affected=set(meta.loc[~kept,"source_id"])
    changed=roles[roles.source_id.isin(affected)]
    clean=np.stack([w.coordinates() for w in windows])
    corrected=[]
    fit_digests={}
    original_models=json.loads((parent/"run.json").read_text())["model_sha256"]
    for fold,g in changed.groupby("outer_fold"):
        fit=json.loads((parent/f"movement_fit_{fold}.json").read_text())
        fit_ids=fit["fit_sources"]
        if set(fit_ids)&affected:
            raise ValueError("Strict pruning would alter the fitted movement reference")
        distance=fit_distance(clean,meta,fit_ids)
        np.testing.assert_allclose(np.asarray(fit["covariance"]),distance.covariance.covariance_,rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(np.asarray(fit["imputation_medians"]),distance.medians,rtol=1e-12,atol=1e-12)
        fit_digests[str(fold)]=file_sha256(parent/f"movement_fit_{fold}.json")
        ck=f"seed_{seed}_fold_{fold}.joblib"
        if file_sha256(models/ck)!=original_models[ck]:
            raise ValueError("Normal predictor differs from parent")
        select=meta.source_id.isin(g.source_id).to_numpy() & kept
        scores,_=score_challenge([w for w,k in zip(windows,select) if k],meta.loc[select].reset_index(drop=True),
                                 distance,joblib.load(models/ck))
        corrected.append(scores)
    adjusted=pd.concat([sc[~sc.source_id.isin(affected)],*corrected],ignore_index=True)
    records=recording_scores(adjusted,roles).assign(challenge="leg")
    original_records=recording_scores(sc,roles)
    canonical_sources=(roles[roles.source_id.isin(adjusted.source_id)].groupby("recording_id").source_id.min())
    canonical=recording_scores(adjusted[adjusted.source_id.isin(canonical_sources)],roles)
    out.mkdir(parents=True,exist_ok=True)
    records.to_csv(out/"recording_scores.csv",index=False)
    canonical.to_csv(out/"canonical_upload_scores.csv",index=False)
    payload=[]
    for label,rec in (("combined_copy_uploads",records),("canonical_upload",canonical)):
        for endpoint in ("focal","broad","parkinsons","stroke","cerebral palsy","myopathic"):
            m,intervals=endpoint_metrics(rec,endpoint,seed=4204,repeats=2000)
            payload.append(dict(copy_handling=label,endpoint=endpoint,status=m["status"],normals=m["normals"],
                                abnormal=m["abnormal"],methods=m.get("metrics",{}),intervals=intervals))
    ids0=set(original_records.loc[original_records.support,"recording_id"])
    ids1=set(records.loc[records.support,"recording_id"])
    receipt=dict(parent=base["identity"],seed=seed,strict_freeze_sha256=file_sha256(design/"design.json"),
       parent_scenario_sha256=file_sha256(parent/"scenario_scores.csv"),movement_fit_checks=fit_digests,
       normal_predictors_verified_against=original_models,common_support_added=sorted(ids1-ids0),
       common_support_lost=sorted(ids0-ids1),results=payload,
       strict_recording_sha256=file_sha256(out/"recording_scores.csv"),canonical_recording_sha256=file_sha256(out/"canonical_upload_scores.csv"),
       runtime_seconds=time.perf_counter()-begin)
    (out/"summary.json").write_text(json.dumps(receipt,indent=2)+"\n")
    cache=parent.parent/f"strict_support_{seed}"
    compute(accepted,ROLES,models,seed,cache,keep_schedule=keep_file)
    endpoint_census(cache,out/"recording_scores.csv",out)
    print("Strict and canonical sensitivities",seed,out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="operation",required=True)
    a=sub.add_parser("freeze")
    for k in ("accepted","schedule","out"):
        a.add_argument(k,type=Path)
    b=sub.add_parser("run")
    for k in ("accepted","parent","design","out"):
        b.add_argument(k,type=Path)
    b.add_argument("--models",type=Path,default=MODEL_ROOT)
    args=p.parse_args()
    if args.operation=="freeze":
        freeze(args.accepted,args.schedule,args.out)
    else:
        estimate(args.accepted,args.parent,args.design,args.models,args.out)
