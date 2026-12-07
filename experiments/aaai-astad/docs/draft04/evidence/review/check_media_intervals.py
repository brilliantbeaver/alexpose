"""Verify current focal original bytes and the published fixed-fit completion interval."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

EXP=Path(__file__).resolve().parents[4]
ROOT=EXP.parents[1]
E=EXP/'docs/draft04/evidence'
output=E/'review'
candidates=pd.read_csv(E/'cohort/candidate_files.csv',keep_default_na=False)
focal=candidates[candidates.manifest_sha256.ne('')]
media=[]
for row in focal.itertuples():
    f=ROOT/row.relative_path
    if f.exists():
        with f.open('rb') as h:
            actual=hashlib.file_digest(h,'sha256').hexdigest()
        media.append(dict(source=row.source_id,path=row.relative_path,sha256=actual,size=f.stat().st_size,declared_candidate=actual==row.sha256,declared_manifest=actual==row.manifest_sha256))
checked=pd.DataFrame(media)
changed=checked[~checked.declared_candidate]
print(changed.to_string(index=False),flush=True)
d=pd.read_csv(EXP/'docs/draft03/advisory/completion_audit_v1/gavd_E_leg_normal_source_losses.csv')
rng=np.random.default_rng(42); boot=[]
for _,part in d.groupby('outer_fold'):
    v=part[['loss_U_both','loss_A_both']].to_numpy()
    indexes=rng.integers(0,len(v),size=(1000,len(v)))
    boot.append(v[indexes].mean(axis=1))
means=np.mean(boot,axis=0); ci=np.quantile(1-means[:,1]/means[:,0],[.025,.975])
report=dict(changed_candidate_rows=changed.to_dict(orient="records"),focal_sources=checked.source.nunique(),candidate_paths=len(checked),matches_focal_manifest=int(checked.declared_manifest.sum()),matched_actual_indices=int(checked.declared_candidate.sum()),bytes=int(checked['size'].sum()),realizable_interval=ci.tolist(),seed=42,n_draws=1000,target_bank='E_leg',input_sha256={str(p.relative_to(EXP)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [EXP/'docs/draft03/advisory/completion_audit_v1/gavd_E_leg_normal_source_losses.csv',E/'cohort/candidate_files.csv']})
(output/'media_and_interval.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
