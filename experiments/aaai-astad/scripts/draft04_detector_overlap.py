"""Compare the focal-folder replay with the same focal endpoint in the final catalog run."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from aaai_gait.data import file_sha256

def compare(focal,broad,out):
    fr=json.loads((focal.parent/"freeze.json").read_text())
    br=json.loads((broad.parent/"freeze.json").read_text())
    fc=pd.read_csv(focal/"recording_scores.csv")
    bc=pd.read_csv(broad/"recording_scores.csv")
    pivot=["recording_id","method","challenge"]
    common=fc.merge(bc,on=pivot,suffixes=("_focal","_broad"),validate="one_to_one")
    different=~np.isclose(common.score_focal,common.score_broad,rtol=1e-10,atol=1e-12)
    scenario_r=common[different & common.challenge.eq("leg")].copy()
    s="wRntYsztIEY"
    def intervals(receipt):
        return sorted({seq for src,seq,_ in receipt["observation_ids"] if src==s})
    def summary(path):
        r=json.loads((path/"metrics.json").read_text())
        return next(e for e in r if e["endpoint"]=="focal" and e["score"]=="score" and e["challenge"]=="leg" and e["stratum"]=="all")
    payload=dict(focal_folder_identity=fr["identity"],final_catalog_identity=br["identity"],
       focal_scores_sha256=file_sha256(focal/"recording_scores.csv"),catalog_scores_sha256=file_sha256(broad/"recording_scores.csv"),
       aggregation="The final paper uses the same final catalog source scores for every endpoint. The earlier intake restricts sequences by folder.",
       multi_folder_source=s,focal_source_sequences=intervals(fr),catalog_source_sequences=intervals(br),
       extra_catalog_sequences=sorted(set(intervals(br))-set(intervals(fr))),changed_recording_ids=sorted(set(scenario_r.recording_id)),
       changed_leg_scores=scenario_r[pivot+["score_focal","score_broad"]].to_dict("records"),
       focal_folder_result=summary(focal),catalog_focal_result=summary(broad))
    out.write_text(json.dumps(payload,indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("focal","broad","output"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    compare(a.focal,a.broad,a.output)
