"""Audit which sequences actually supply a finite movement descriptor before imputation."""
import argparse
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

from aaai_gait.data import file_sha256
from aaai_gait.draft04_detector import repair_batch
from aaai_gait.draft04_detector_windows import EXPERIMENT, SCENARIOS, footprint, materialize
from aaai_gait.iteration_scoring import FOCAL, local_movement_features

METHODS = ("visible", "interpolation", "own_A", "both_A", "both_X")


def support(values, side):
    descriptors, names = local_movement_features(values)
    finite = np.isfinite(descriptors)
    challenged = [n.startswith((side + "_ankle_", side + "_knee_")) for n in names]
    return np.column_stack([finite.any(axis=1), finite[:, challenged].any(axis=1)])


def compute(accepted, role_path, models, seed, output, keep_schedule=None):
    begin = time.perf_counter()
    roles = pd.read_csv(role_path)
    windows, meta = materialize(accepted)
    if keep_schedule is not None:
        keys=["source_id","sequence_id","start_sample"]
        flags=pd.read_csv(keep_schedule)[keys+["keep_source_clock_disjoint"]]
        matched=meta.merge(flags,on=keys,how="left",validate="one_to_one")
        if len(flags)!=len(meta) or matched.keep_source_clock_disjoint.isna().any():
            raise ValueError("The source-clock schedule and poses disagree")
        mask=matched.keep_source_clock_disjoint.to_numpy(dtype=bool)
        windows=[w for w,k in zip(windows,mask) if k]
        meta=meta[mask].reset_index(drop=True)
    info = meta.merge(roles[["source_id", "outer_fold", "cluster_id", "recording_id", "binary_label","categories",
                             *[f"role_fold_{f}" for f in range(4)]]], on="source_id", validate="many_to_one")
    outer = info.outer_fold.to_numpy()
    eligible = np.array([getattr(row, f"role_fold_{row.outer_fold}") == "test" for row in info.itertuples()])
    info = info.loc[eligible].reset_index(drop=True)
    windows = [w for w, keep in zip(windows, eligible) if keep]
    outer = outer[eligible]
    checkpoints = {f: models / f"seed_{seed}_fold_{f}.joblib" for f in sorted(set(outer))}
    bundles = {f:joblib.load(path) for f,path in checkpoints.items()}
    identifiers = ["source_id","sequence_id","recording_id","cluster_id","outer_fold","binary_label","categories"]
    grouper = [info[k] for k in identifiers]
    counted = []
    window_flags = {name:[] for name in METHODS}
    checks = 0
    evaluated = 0
    for side, offset in SCENARIOS:
        hidden = footprint(side, offset)
        values = np.stack([w.coordinates(side, offset) for w in windows])
        visible = support(values, side)
        flags = {name:visible.copy() for name in METHODS}
        for fold in bundles:
            fold_indexes = np.flatnonzero(outer == fold)
            # A surviving finite descriptor cannot disappear when fills add coordinates to
            # a disjoint missing block. Check this property on examples from every fold
            # and calculate all methods on every window lacking any challenged-side descriptor.
            probe = fold_indexes[:min(3,len(fold_indexes))]
            needed = fold_indexes[~visible[fold_indexes,1]]
            indexes = np.union1d(needed, probe)
            if len(indexes) == 0:
                continue
            calculated = repair_batch(values[indexes], hidden, bundles[fold])
            for name, observations in calculated.items():
                measured = support(observations, side)
                if (visible[indexes] & ~measured).any():
                    raise AssertionError(f"A finite observable descriptor was lost by {name}")
                flags[name][indexes] = measured
            checks += len(probe)
            evaluated += len(needed)
        for name in METHODS:
            window_flags[name].append(flags[name])
            frame = pd.DataFrame(flags[name], columns=["finite_any", "finite_challenged_side"])
            # mean() in the frozen aggregator ignores NaN. Any finite window descriptor
            # therefore supplies at least one pre-imputation sequence mean for this scenario.
            grouped = frame.groupby(grouper,sort=True).any().reset_index()
            grouped["method"],grouped["side"],grouped["start"] = name,side,offset
            counted.append(grouped)
    by_scenario = pd.concat(counted,ignore_index=True)
    all_cols = identifiers + ["method"]
    tally = by_scenario.groupby(all_cols).agg(
        scenarios_any_descriptor=("finite_any", "sum"),
        scenarios_challenged_side=("finite_challenged_side","sum"),
        n_scenarios=("start","size")).reset_index()
    if not tally.n_scenarios.eq(8).all():
        raise ValueError("Missing scenario")
    sizes = info.groupby(["source_id","sequence_id"]).size().rename("scheduled_windows").reset_index()
    tally = tally.merge(sizes,on=["source_id","sequence_id"],validate="many_to_one")
    window_rows=[]
    for method, flags in window_flags.items():
        block=np.stack(flags,axis=1)
        status=info[["source_id","sequence_id"]].copy()
        status["windows_finite_some"]=block[:,:,0].any(axis=1)
        status["windows_finite_all_eight"]=block[:,:,0].all(axis=1)
        status["windows_challenged_some"]=block[:,:,1].any(axis=1)
        status["windows_challenged_all_eight"]=block[:,:,1].all(axis=1)
        status=status.groupby(["source_id","sequence_id"]).sum().reset_index()
        status["method"]=method
        window_rows.append(status)
    tally=tally.merge(pd.concat(window_rows),on=["source_id","sequence_id","method"],validate="one_to_one")
    output.mkdir(exist_ok=True,parents=True)
    tally.to_csv(output/"sequence_rows.csv",index=False)
    by_scenario.to_csv(output/"sequence_scenario_rows.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    receipt = dict(seed=seed, accepted_sha256=file_sha256(accepted),roles_sha256=file_sha256(role_path),
                   models={p.name:file_sha256(p) for p in checkpoints.values()},windows=len(info),
                   keep_schedule_sha256=file_sha256(keep_schedule) if keep_schedule is not None else None,
                   scheduled_sequences=len(sizes),source_identities=sorted(set(info.source_id)),n_scenarios=8,
                   finite_definition="At least one finite value among the 16 pre-imputation descriptors in at least one window of the sequence for that scenario.",
                   side_definition="At least one of the six descriptors of the challenged ankle or knee is finite.",
                   sentinel_window_scenarios_per_method=checks,additional_side_missing_window_scenarios_per_method=evaluated,
                   code_sha256=file_sha256(Path(__file__)),output_sha256={p.name:file_sha256(p) for p in
                       [output/"sequence_rows.csv", output/"sequence_scenario_rows.csv.gz"]},runtime_seconds=time.perf_counter()-begin)
    (output/"sequence_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(seed, len(sizes), len(info), output, flush=True)


def endpoint_census(source, scores, destination):
    rows = pd.read_csv(source/"sequence_rows.csv")
    ranking = pd.read_csv(scores)
    ranking = ranking[ranking.challenge.eq("leg") & ranking.method.eq("visible") & ranking.support]
    rows = rows[rows.recording_id.isin(ranking.recording_id)]
    scenario_rows=pd.read_csv(source/"sequence_scenario_rows.csv.gz")
    visible_rows=scenario_rows[scenario_rows.method.eq("visible") & scenario_rows.recording_id.isin(ranking.recording_id)]
    canonical_sources=visible_rows.groupby("recording_id").source_id.min()
    canon=visible_rows[visible_rows.source_id.isin(canonical_sources)]
    canon_support=canon.groupby(["recording_id","side","start"]).finite_challenged_side.any().groupby("recording_id").all()
    canonical_ids=set(canon_support.index[canon_support])
    table=[]
    for name in ("focal","broad",*FOCAL[1:]):
        labels = set(FOCAL[1:]) if name == "focal" else {name}
        ep = rows if name=="broad" else rows[
            rows.binary_label.eq(0) | rows.categories.map(lambda c: bool(set(c.split("|")) & labels))]
        for admission, selected in (("common_recordings",ep),
                                    ("canonical_upload",ep[ep.source_id.isin(canonical_sources) & ep.recording_id.isin(canonical_ids)])):
            for method,g in selected.groupby("method"):
                for stratum,part in (("both",g),("normal",g[g.binary_label==0]),("abnormal",g[g.binary_label==1])):
                    table.append(dict(endpoint=name,admission=admission,method=method,binary_class=stratum,
                       scheduled_sequences=len(part),scheduled_windows=int(part.scheduled_windows.sum()),
                       contributed_windows_any=int(part.windows_finite_some.sum()),
                       contributed_windows_all_eight=int(part.windows_finite_all_eight.sum()),
                       challenged_windows_any=int(part.windows_challenged_some.sum()),
                       challenged_windows_all_eight=int(part.windows_challenged_all_eight.sum()),
                       uploads=int(part.source_id.nunique()),recordings=int(part.recording_id.nunique()),
                       resampling_groups=int(part.cluster_id.nunique()),finite_in_any_scenario=int((part.scenarios_any_descriptor>0).sum()),
                       finite_in_all_eight=int((part.scenarios_any_descriptor==8).sum()),
                       challenged_side_any=int((part.scenarios_challenged_side>0).sum()),
                       challenged_side_all_eight=int((part.scenarios_challenged_side==8).sum())))
    destination.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(table).to_csv(destination/"sequence_contribution.csv",index=False)
    rows.to_csv(destination/"sequence_contribution_rows.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    selected = [r for r in table if r["admission"]=="common_recordings" and r["method"] in ("visible","both_A")]
    (destination/"sequence_contribution.json").write_text(json.dumps(dict(
        sequence_receipt_sha256=file_sha256(source/"sequence_receipt.json"),ranking_sha256=file_sha256(scores),
        complete_csv_sha256=file_sha256(destination/"sequence_contribution.csv"),
        rows_sha256=file_sha256(destination/"sequence_contribution_rows.csv.gz"),all_scheduled_rows_sha256=file_sha256(source/"sequence_rows.csv"),rows=selected),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest="command",required=True)
    a=s.add_parser("compute")
    for field in ("accepted","models","output"):
        a.add_argument(field,type=Path)
    a.add_argument("--roles",type=Path,default=EXPERIMENT/"docs/draft04/evidence/detection/final_catalog_roles.csv")
    a.add_argument("--seed",type=int,choices=(42,1042),default=42)
    a.add_argument("--keep-schedule",type=Path)
    b=s.add_parser("summarize")
    for field in ("source","scores","destination"):
        b.add_argument(field,type=Path)
    args=p.parse_args()
    if args.command=="compute":
        compute(args.accepted,args.roles,args.models,args.seed,args.output,args.keep_schedule)
    else:
        endpoint_census(args.source,args.scores,args.destination)
