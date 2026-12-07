"""Group copied Parkinsons footage and additional related filming series."""
import argparse
from pathlib import Path

import pandas as pd

import draft04_detector_roles as original
from aaai_gait.study_data import build_study_manifest

REPEATED = ("_Wn9oYGpRdM", "t1IkEAkBSz4")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("registry",type=Path)
    args=p.parse_args()
    d=original.EXPERIMENT/"docs/draft04/evidence"
    groups=pd.read_csv(d/"cohort/full_related_recordings.csv")
    # Treat the uploaded compilations as one conservatively defined recording because
    # several annotated takes recur across uploads. Other linked series retain each recording.
    original.CONFIRMED_DUPLICATES=(*original.CONFIRMED_DUPLICATES,REPEATED)
    linked=[*original.CONFIRMED_DUPLICATES,*groups.groupby("series").source_id.apply(list)]
    updated=original.build_roles(args.registry,build_study_manifest(original.EXPERIMENT.parents[1]),linked)
    normals=updated.binary_label.eq(0)
    extra=normals & ~updated.historical
    for f in range(4):
        role=f"role_fold_{f}"
        auxiliary=extra & updated[role].isin(["train","reference"])
        updated.loc[auxiliary,role]="auxiliary"
        updated.loc[auxiliary,f"inner_fold_{f}"]=-1
        used=updated[updated[role].isin(["train","reference","test"])]
        assert used.groupby("cluster_id")[role].nunique().max()==1
    assert updated.loc[updated.source_id.isin(REPEATED),"recording_id"].nunique()==1
    out=d/"detection"
    updated.to_csv(out/"reviewed_catalog_roles.csv",index=False)
    updated[normals].to_csv(out/"reviewed_normal_roles.csv",index=False)
    # Reuse reduced-normal checkpoints only if ALL input source and inner/outer assignments agree.
    previous=pd.read_csv(out/"normal_roles.csv")
    accepted=pd.read_csv(d/"cohort/accepted_normal_sequences.csv").source_id
    for f in range(4):
        fields=["source_id",f"role_fold_{f}",f"inner_fold_{f}"]
        a=previous[previous.source_id.isin(accepted)][fields].sort_values("source_id").reset_index(drop=True)
        b=updated[updated.source_id.isin(accepted)][fields].sort_values("source_id").reset_index(drop=True)
        pd.testing.assert_frame_equal(a,b)
    print("The 25 accepted normals retain all original source roles and inner assignments.")
