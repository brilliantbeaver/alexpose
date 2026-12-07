"""Freeze the final catalog grouping, including copies discovered outside focal folders."""
import argparse
from pathlib import Path
import pandas as pd

import draft04_detector_roles as original
from aaai_gait.study_data import build_study_manifest


def create(registry, related, copies, out):
    related=pd.read_csv(related)
    exact=pd.read_csv(copies)
    pairs=list(exact[["source_a","source_b"]].itertuples(index=False,name=None))
    if not set(original.CONFIRMED_DUPLICATES).issubset(set(pairs)):
        raise ValueError("The confirmed copy table must include the previously known duplicate pair")
    original.CONFIRMED_DUPLICATES=tuple(pairs)
    groups=pairs+related.groupby("series").source_id.apply(list).tolist()
    frame=original.build_roles(registry,build_study_manifest(original.EXPERIMENT.parents[1]),groups)
    extra=frame.binary_label.eq(0)&~frame.historical
    for fold in range(4):
        role=f"role_fold_{fold}"
        other=extra&frame[role].isin(["train","reference"])
        frame.loc[other,role]="auxiliary"
        frame.loc[other,f"inner_fold_{fold}"]=-1
        effective=frame[frame[role].isin(["train","reference","test"])]
        assert effective.groupby("cluster_id")[role].nunique().max()==1
    for group in pairs:
        assert frame[frame.source_id.isin(group)].recording_id.nunique()==1
    old=pd.read_csv(out/"reviewed_normal_roles.csv")
    new=frame[frame.binary_label.eq(0)]
    fields=["source_id","outer_fold",*[f"{kind}_fold_{f}" for kind in ("role","inner") for f in range(4)]]
    pd.testing.assert_frame_equal(old[fields].reset_index(drop=True),new[fields].reset_index(drop=True))
    frame.to_csv(out/"final_catalog_roles.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("registry",type=Path)
    p.add_argument("related",type=Path)
    p.add_argument("copies",type=Path)
    a=p.parse_args()
    create(a.registry,a.related,a.copies,original.EXPERIMENT/"docs/draft04/evidence/detection")
