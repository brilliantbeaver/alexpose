"""Export the source rows underlying the earlier anomaly rankings."""
import argparse
from pathlib import Path
import hashlib
import json
import pandas as pd
from aaai_gait.iteration_scoring import ranking_metrics
from draft04_publication import EV,BASE

def export(snap):
    e=json.loads((BASE/'docs/draft03/study_evidence.json').read_text())
    out=EV/'historical'
    out.mkdir(exist_ok=True)
    ledger={}
    for tag,run,name in [('video',e['protocol_hash'],'source_scores.csv'),('angles',e['external_protocol_hash'],'scores.csv')]:
        p=snap/run/name
        h=hashlib.sha256(p.read_bytes()).hexdigest()
        assert h==e['numerical_sources'][f'artifacts/iteration02/{run}/{name}']
        a=pd.read_csv(p)
        if tag=='video':
            a=a[a.policy.eq('U')&a.bank.eq('U')]
        fields=['source_id','binary_label','outer_fold','cluster_id','focal_eligible','M','S']
        if tag=='video': fields.append('categories')
        a=a[fields]
        assert a.source_id.is_unique
        a.to_csv(out/(tag+'_scores.csv'),index=False)
        focal=a[a.focal_eligible]
        ledger[tag]=dict(run=run,source_sha256=h,unit_rows=len(a),focal=len(focal),M=ranking_metrics(focal,'M'),S=ranking_metrics(focal,'S'))
    vid=snap/e['protocol_hash']
    f=vid/'window_metadata.csv'
    expected=json.loads((vid/'artifact_hashes.json').read_text())['window_metadata.csv']
    assert hashlib.sha256(f.read_bytes()).hexdigest()==expected
    meta=pd.read_csv(f)
    membership=meta.groupby(['source_id','sequence_id']).size().rename('windows').reset_index()
    membership.to_csv(out/'sequence_membership.csv',index=False)
    scores=pd.read_csv(out/'video_scores.csv')
    counts={}
    for name,group in [('normal',scores[scores.binary_label.eq(0)]),('focal',scores[scores.focal_eligible]),('broad',scores)]:
        a=membership[membership.source_id.isin(group.source_id)]
        counts[name]=dict(sequences=len(a),recordings=a.source_id.nunique(),windows=int(a.windows.sum()))
    catalog = pd.read_csv(EV/'cohort/sequences.csv', usecols=['source_id','sequence_id','label'])
    focal_ids = scores.loc[scores.focal_eligible,'source_id']
    focal = membership[membership.source_id.isin(focal_ids)].merge(catalog,on=['source_id','sequence_id'],validate='one_to_one')
    assert len(focal)==counts['focal']['sequences']
    folder_counts = {name:len(rows) for name,rows in focal.groupby('label')}
    (out/'sequence_counts.json').write_text(json.dumps(dict(window_metadata_sha256=expected,counts=counts,
        focal_recording_sequences_by_annotation_folder=folder_counts),indent=2)+'\n')
    (out/'replay.json').write_text(json.dumps(ledger,indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    export(parser.parse_args().archive)
