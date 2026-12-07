"""Freeze and execute the simulated missing-leg detector with declared input identities."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

from aaai_gait.data import file_sha256
from aaai_gait.draft04_detector import (affected_recordings, endpoint_metrics, fit_distance,
    natural_gaps, nuisance_challenge, recording_scores, score_challenge)
from aaai_gait.draft04_detector_windows import EXPERIMENT, SCENARIOS, materialize

EVIDENCE = EXPERIMENT / "docs/draft04/evidence/detection"
ROLES = EVIDENCE / "catalog_roles.csv"
CONFIG = dict(scenarios=SCENARIOS, joint_groups={"left":[25,27,29,31],"right":[26,28,30,32]},
              anchors=[11,12,23,24], draws=[42,1042], bootstrap=2000, bootstrap_seed=4204,
              normal_role_reference="historical source registry b6796eb9",
              comparator="both_A - visible", influence="one recording removed",
              support="at least one visible ankle or knee descriptor on the challenged side in each scenario",
              coverage="one systematically selected interval per reviewed recording; sensitivity",
              direction="higher distances indicate more unusual movement")
SOURCES = [
    "aaai_gait/draft04_detector.py", "aaai_gait/draft04_detector_windows.py",
    "aaai_gait/draft04_masks.py", "aaai_gait/data.py", "aaai_gait/iteration_scoring.py",
    "aaai_gait/retained_prediction.py", "aaai_gait/masking.py",
    "scripts/draft04_detector_run.py", "scripts/draft04_detector_roles.py",
    "docs/draft04/evidence/detection/catalog_roles.csv",
]


def dump(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2, default=lambda a: a.item()) + "\n")


def prepare(accepted, output):
    windows, meta = materialize(accepted)
    roles = pd.read_csv(ROLES)
    if set(meta.source_id) - set(roles.source_id):
        raise ValueError("Unregistered source")
    freeze = dict(config=CONFIG, code_sha256={p:file_sha256(EXPERIMENT/p) for p in SOURCES},
                  accepted_rows_sha256=file_sha256(accepted),
                  observation_ids=list(meta[["source_id","sequence_id","start_sample"]].itertuples(index=False,name=None)))
    identity = hashlib.sha256(json.dumps(freeze,sort_keys=True).encode()).hexdigest()[:20]
    folder = Path(output) / identity
    folder.mkdir(exist_ok=True,parents=True)
    path = folder/"freeze.json"
    if not path.exists():
        dump(path, freeze | {"identity":identity,"frozen_at_utc":datetime.now(timezone.utc).isoformat()})
    return windows,meta,roles,folder


def run(accepted, model_dir, output, seeds, public):
    tick = time.perf_counter()
    windows,meta,roles,folder = prepare(accepted,output)
    clean = np.stack([w.coordinates() for w in windows]) if windows else np.empty((0,32,16,2))
    source_support = set(meta.source_id)
    ledgers = []
    for fold in range(4):
        for row in roles.itertuples(index=False):
            ledgers.append(dict(fold=fold, source_id=row.source_id, cluster_id=row.cluster_id,
                                role=getattr(row,f"role_fold_{fold}"), binary_label=row.binary_label,
                                historical=row.historical, has_window=row.source_id in source_support,
                                categories=row.categories))
    pd.DataFrame(ledgers).to_csv(folder/"role_coverage.csv",index=False)
    # Source support for fitting depends only on the clean fitting observations.
    for seed in seeds:
        dest=folder/f"seed_{seed}"
        dest.mkdir(exist_ok=True)
        all_scenarios=[]; changes=[]; natural=[]; states=[]; model_hashes={}
        for fold in range(4):
            fr=roles.set_index("source_id")[f"role_fold_{fold}"]
            fit=list(sorted(set(fr[fr=="train"].index)&source_support))
            train=meta.source_id.isin(fit)
            test=meta.source_id.map(fr).eq("test")
            model=model_dir/f"seed_{seed}_fold_{fold}.joblib"
            state=dict(fold=fold,fit=len(fit),reference=len(set(fr[fr=="reference"].index)&source_support),
                       test_normals=int(roles[roles.source_id.isin(meta.loc[test,"source_id"])].binary_label.eq(0).sum()))
            states.append(state)
            if len(fit)<2 or not test.any():
                state["status"]="insufficient_clean_fit_or_test"; continue
            bundles=joblib.load(model) if model.is_file() else None
            if bundles:
                model_hashes[model.name]=file_sha256(model)
                recorded=set(bundles["A"].base.metadata["normal_sources"])
                if not recorded.issubset(set(fit)) or any(fr[s]!="train" for s in recorded):
                    raise ValueError("Checkpoint fitting sources disagree with frozen roles")
            from aaai_gait.iteration_scoring import local_movement_features
            df, _ = local_movement_features(clean[train], 15.)
            observed = np.isfinite(df).any(axis=1)
            fit = sorted(set(meta.loc[train].source_id[observed]))
            state["fit_with_descriptor"] = len(fit)
            if len(fit) < 2:
                state["status"] = "insufficient_observed_fitting_descriptors"
                continue
            train = meta.source_id.isin(fit)
            state["status"]="fitted_ridge" if bundles else "visible_and_interpolation_only"
            clean_fit=fit_distance(clean,meta,fit)
            dump(dest/f"movement_fit_{fold}.json",clean_fit.audit())
            held=[w for w,use in zip(windows,test) if use]
            fitting=[w for w,use in zip(windows,train) if use]
            held_meta=meta[test].reset_index(drop=True)
            fit_meta=meta[train].reset_index(drop=True)
            natural.append(natural_gaps(fitting,fit_meta).assign(outer_fold=fold))
            for single,challenge in [(False,"leg"),(True,"ankle")]:
                sc,ch=score_challenge(held,held_meta,clean_fit,bundles,single)
                if not single:
                    nu=nuisance_challenge(fitting,fit_meta,held,held_meta,fit,sc)
                    sc=pd.concat([sc,nu],ignore_index=True)
                sc["challenge"],ch["challenge"]=challenge,challenge
                ch["outer_fold"]=fold
                all_scenarios.append(sc); changes.append(ch)
        dump(dest/"fit_status.json", states)
        if all_scenarios:
            scenario=pd.concat(all_scenarios,ignore_index=True)
            scenario.to_csv(dest/"scenario_scores.csv",index=False)
            pd.concat(changes,ignore_index=True).to_csv(dest/"descriptor_changes.csv",index=False)
            pd.concat(natural,ignore_index=True).to_csv(dest/"natural_gaps.csv",index=False)
            reports=[]; intervals=[]; recordings=[]
            for challenge,group in scenario.groupby("challenge"):
                rec=recording_scores(group,roles)
                recordings.append(rec.assign(challenge=challenge))
                views=meta.groupby("source_id").view.agg(lambda x: "|".join(sorted(set(x))))
                view_by_cluster=roles.assign(view=roles.source_id.map(views)).groupby("recording_id").view.agg(lambda x: "|".join(sorted(set(x.dropna()))))
                strata=[("all",rec)]
                if challenge=="leg":
                    strata.extend(("view_"+str(v),rec[rec.recording_id.map(view_by_cluster)==v])
                                  for v in sorted(set(view_by_cluster)) if v and "|" not in v and "," not in v)
                    affected_recordings(rec).to_csv(dest/"influence.csv",index=False)
                for stratum,frame in strata:
                    for endpoint in ("focal","broad","stroke","myopathic","parkinsons","cerebral palsy"):
                        for metric in ("score","available_score"):
                            result,deltas=endpoint_metrics(frame,endpoint,metric,repeats=CONFIG["bootstrap"])
                            reports.append(result | {"challenge":challenge,"stratum":stratum})
                            intervals.extend(row | {"challenge":challenge,"stratum":stratum} for row in deltas)
            all_records = pd.concat(recordings,ignore_index=True)
            all_records.to_csv(dest/"recording_scores.csv",index=False)
            have = all_records[all_records.challenge=="leg"].copy()
            source_context=meta.drop_duplicates(["source_id","view","assistance"]).merge(
                roles[["source_id","recording_id"]],on="source_id")
            coverage=have.merge(source_context[["recording_id","view","assistance"]].drop_duplicates(),on="recording_id")
            coverage.groupby(["categories","view","assistance","method"],dropna=False).agg(
                recordings=("recording_id","nunique"), supported=("support","sum"),
                mean_imputed_fraction=("imputed_fraction","mean"),
                mean_filled_fraction=("filled_fraction","mean")).reset_index().to_csv(dest/"coverage.csv",index=False)
            desc=pd.concat(changes,ignore_index=True)
            desc=desc[desc.challenge=="leg"].merge(roles[["source_id","categories"]],on="source_id")
            per_source=desc.groupby(["categories","source_id","descriptor","method"]).change_from_visible.mean()
            per_source.groupby(["categories","descriptor","method"]).agg(["count","mean","median"]).to_csv(dest/"excursion_asymmetry.csv")
            primary=[r for r in reports if r["stratum"]=="all" and r["challenge"]=="leg" and r["score"]=="score"]
            per_condition=[r for r in primary if r["endpoint"] not in ("broad","focal")]
            equal=[]
            if len(per_condition)==4 and all(r["status"]=="complete" for r in per_condition):
                for method in set.intersection(*(set(r["metrics"]) for r in per_condition)):
                    equal.append(dict(method=method,auroc=np.mean([r["metrics"][method]["auroc"] for r in per_condition]),
                                      average_precision=np.mean([r["metrics"][method]["average_precision"] for r in per_condition])))
            dump(dest/"equal_condition_mean.json",equal)

            dump(dest/"metrics.json",reports)
            pd.DataFrame(intervals).to_csv(dest/"paired_intervals.csv",index=False)
            if public:
                out=EVIDENCE/f"seed_{seed}"
                out.mkdir(exist_ok=True)
                for name in ("recording_scores.csv","paired_intervals.csv","fit_status.json","influence.csv","coverage.csv","excursion_asymmetry.csv","equal_condition_mean.json"):
                    if (dest/name).is_file():
                        (out/name).write_bytes((dest/name).read_bytes())
                main=[r for r in reports if r["stratum"]=="all" and r["challenge"]=="leg" and r["score"]=="score"]
                dump(out/"metrics.json",main)
        dump(dest/"run.json",dict(identity=folder.name,seed=seed,model_sha256=model_hashes,
                                  runtime_seconds=time.perf_counter()-tick,
                                  code_and_inputs=file_sha256(folder/"freeze.json"),
                                  outputs={p.name:file_sha256(p) for p in sorted(dest.iterdir()) if p.is_file() and p.name!="run.json"}))
    if public:
        (EVIDENCE/"freeze.json").write_bytes((folder/"freeze.json").read_bytes())
        (EVIDENCE/"role_coverage.csv").write_bytes((folder/"role_coverage.csv").read_bytes())
    print(folder.name,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accepted",type=Path)
    parser.add_argument("--models",type=Path)
    parser.add_argument("--output",type=Path,default=EXPERIMENT/"artifacts/draft04/detection")
    parser.add_argument("--seed",type=int,action="append",choices=(42,1042))
    parser.add_argument("--freeze-only",action="store_true")
    parser.add_argument("--publish",action="store_true")
    args=parser.parse_args()
    if args.freeze_only:
        print(prepare(args.accepted,args.output)[-1])
    elif args.models is None:
        parser.error("supply --models after freezing the selected input")
    else:
        run(args.accepted,args.models,args.output,args.seed or [42,1042],args.publish)
