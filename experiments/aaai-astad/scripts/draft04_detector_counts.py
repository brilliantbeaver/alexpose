"""Trace each supported recording score back to windows, sequences and related uploads."""
import argparse
import json
from pathlib import Path

import pandas as pd

from aaai_gait.draft04_detector import recording_scores,endpoint_metrics
from aaai_gait.draft04_detector_windows import EXPERIMENT
from aaai_gait.iteration_scoring import FOCAL


def counts(run,output):
    freeze=json.loads((run.parent/"freeze.json").read_text())
    inputs=[p for p in freeze["code_sha256"] if p.endswith("catalog_roles.csv")]
    role_path=freeze["config"].get("role_table", next((p for p in inputs if p.endswith("reviewed_catalog_roles.csv")),inputs[0]))
    roles=pd.read_csv(EXPERIMENT/role_path)
    window=pd.DataFrame(freeze["observation_ids"],columns=["source_id","sequence_id","start_sample"])
    window=window.merge(roles,on="source_id",validate="many_to_one")
    scores=pd.read_csv(run/"recording_scores.csv")
    sc=pd.read_csv(run/"scenario_scores.csv")
    vis=scores[scores.challenge.eq("leg") & scores.method.eq("visible")]
    sub=sc[sc.challenge.eq("leg")]
    rows=[]
    def census(name,part):
        return dict(stage=name,windows=len(part),source_sequence_pairs=len(part[["source_id","sequence_id"]].drop_duplicates()),
                    uploads=part.source_id.nunique(),recordings=part.recording_id.nunique(),resampling_groups=part.cluster_id.nunique())
    for ep in ("focal","broad",*FOCAL[1:]):
        if ep=="broad":
            panel=vis
        else:
            labels=set(FOCAL[1:]) if ep=="focal" else {ep}
            panel=vis[vis.binary_label.eq(0) | vis.categories.map(lambda c: bool(set(c.split("|")) & labels))]
        records=panel[panel.support].recording_id
        observed=window[window.recording_id.isin(panel.recording_id)]
        common=observed[observed.recording_id.isin(records)]
        # Whole-upload sensitivity: the original camera takes cannot be uniquely enumerated
        # from separate GAVD sequence identifiers. One available upload per confirmed copy group.
        kept=common.groupby("recording_id").source_id.min()
        canonical=common[common.source_id.isin(kept)]
        cs=[census("observable_or_fallback_before_support",observed),
            census("common_support_combining_confirmed_duplicate_uploads",common),
            census("canonical_upload_per_recording",canonical)]
        by_class={k:[census("common_support",common[common.binary_label.eq(v)]),
                     census("canonical_upload",canonical[canonical.binary_label.eq(v)])]
                  for k,v in (("normal",0),("abnormal",1))}
        reduced=sub[sub.source_id.isin(kept)]
        result,interval=endpoint_metrics(recording_scores(reduced,roles),ep)
        delta=next((r for r in interval if r["comparator"]=="visible"),{})
        rows.append(dict(endpoint=ep,census=cs,by_class=by_class,
                         excluded_copy_uploads=sorted(set(common.source_id)-set(kept)),
                         canonical_metrics=result.get("metrics",{}),canonical_paired_ranking=delta))
    out=dict(identity=freeze["identity"],seed=int(run.name.split("_")[-1]),endpoints=rows,
             interpretation="Unique upload/sequence identifiers with scheduled windows among common-support recording IDs. The primary combines known overlapping compilations. Their source-sequence counts remain distinct; the number of unique underlying walks is unknown. Canonical sensitivity retains the first alphabetical available upload per known recording copy group.")
    (output/"sequence_coverage.json").write_text(json.dumps(out,indent=2)+"\n")
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    counts(a.run,a.output)
