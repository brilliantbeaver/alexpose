"""Challenge raw hidden-value invariance and audit the effective role counts."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from aaai_gait.data import file_sha256
from aaai_gait.draft04_detector import interpolate_visible
from aaai_gait.draft04_detector_windows import EXPERIMENT, SCENARIOS, footprint, materialize
from aaai_gait.iteration_scoring import local_movement_features
from aaai_gait.retained_prediction import build_features, patches


def check(accepted, destination, roles_path, maximum_windows=None):
    start_time = time.perf_counter()
    windows,meta=materialize(accepted)
    loaded_count=len(windows)
    if maximum_windows is not None:
        if maximum_windows < 1:
            raise ValueError("At least one test window per upload is required")
        keep=[]
        for _,g in meta.groupby("source_id",sort=True):
            indices=g.index.to_numpy()
            keep.extend(indices[np.linspace(0,len(indices)-1,min(maximum_windows,len(indices)),dtype=int)])
        windows=[windows[i] for i in keep]
        meta=meta.iloc[keep].reset_index(drop=True)
    checked=0; modified=0
    for w in windows:
        for side,start in SCENARIOS:
            hidden=footprint(side,start)
            shifted=(w.times-w.start_seconds)*15
            raw=np.ix_((shifted>=start-1e-7)&(shifted<start+8-1e-7),hidden.any(0))
            xy,conf=w.xy.copy(),w.confidence.copy()
            xy[raw]=[1e12,-7e12]
            conf[raw]=np.nan
            v=w.coordinates(side,start)
            u=replace(w,xy=xy,confidence=conf).coordinates(side,start)
            np.testing.assert_equal(u,v)
            p=interpolate_visible(v,hidden); p2=interpolate_visible(u,hidden)
            np.testing.assert_equal(p, p2)
            np.testing.assert_equal(local_movement_features(p[None])[0],local_movement_features(p2[None])[0])
            mask=hidden.reshape(8,4,16).all(axis=1).ravel()
            q=np.flatnonzero(mask)
            def features(observed):
                b=build_features(np.repeat(patches(observed[None]),len(q),axis=0),
                                 np.broadcast_to(mask,(len(q),128)),q)
                assert np.isnan(b.target).all()
                return np.c_[b.own,b.own_extra,b.other]
            np.testing.assert_equal(features(u),features(v))
            checked+=1
            modified+=int(np.isfinite(w.xy[raw]).all(-1).sum())
    roles=pd.read_csv(roles_path)
    counts=[]
    for f in range(4):
        key=f"role_fold_{f}"
        used=roles[roles[key].isin(["train","reference","test"])]
        assert used.groupby("cluster_id")[key].nunique().max()==1
        fits=used[used[key]=="train"]
        assert fits.groupby("cluster_id")[f"inner_fold_{f}"].nunique().max()==1
        present=roles.binary_label.eq(0)&roles.source_id.isin(set(meta.source_id))
        for role in ("train","reference","test"):
            eligible=roles[present&roles[key].eq(role)]
            counts.append(dict(outer_fold=f,role=role,
                 historical_sources=int((roles.binary_label.eq(0)&roles[f"historical_role_fold_{f}"].eq(role)).sum()),
                 accepted_normal_sources=len(eligible), accepted_normal_groups=int(eligible.cluster_id.nunique())))
    result=dict(accepted_sha256=file_sha256(accepted),roles_sha256=file_sha256(roles_path),
                total_scheduled_windows=loaded_count,maximum_windows_per_source=maximum_windows,
                window_selection="evenly spaced original window order within each upload",
                windows=len(windows),sources=int(meta.source_id.nunique()),scenarios_verified=checked,
                finite_raw_landmarks_perturbed=modified,role_counts=counts,
                checks=["identical preprocessing, retained predictor features, interpolation and descriptors",
                        "all hidden target feature tensors were NaN","related clusters share outer and inner assignments"],
                runtime_seconds=time.perf_counter()-start_time)
    destination.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("role_counts","checks")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("accepted",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--roles",type=Path,default=EXPERIMENT/"docs/draft04/evidence/detection/reviewed_catalog_roles.csv")
    p.add_argument("--windows-per-source",type=int,default=None)
    args=p.parse_args()
    check(args.accepted,args.output,args.roles,args.windows_per_source)
