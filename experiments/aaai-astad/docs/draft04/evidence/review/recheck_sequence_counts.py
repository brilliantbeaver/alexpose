"""Recount contributor sequences from individual rows within admitted recording IDs."""
import json
from pathlib import Path
import pandas as pd
from recheck_full_detector import PUBLIC,REVIEW,digest


def count():
    out={}
    for seed in (42,1042):
        for schedule in ['sequence','strict']:
            path=PUBLIC/f'seed_{seed}'
            if schedule=='strict':path=path/'clock_disjoint'
            counts=path/'sequence_contribution_rows.csv.gz'; scores=path/'recording_scores.csv'; data=pd.read_csv(counts)
            admitted=pd.read_csv(scores).query("challenge=='leg'").groupby('recording_id').support.all()
            part=data[data.recording_id.isin(admitted[admitted].index)]
            p=part[part.method.eq('both_A')]
            focal=p.categories.map(lambda s:bool(set(s.split('|'))&{'normal','stroke','cerebral palsy','parkinsons','myopathic'}))
            result={}
            for name,d in [('focal',p[focal]),('broad',p)]:
                assert d.sequence_id.is_unique and d.n_scenarios.eq(8).all()
                result[name]=dict(intervals=len(d),all_eight=int(d.scenarios_any_descriptor.eq(8).sum()),some=int(d.scenarios_any_descriptor.gt(0).sum()),side_specific_all_eight=int(d.scenarios_challenged_side.eq(8).sum()),windows=int(d.scheduled_windows.sum()),uploads=d.source_id.nunique(),groups=d.cluster_id.nunique())
            out[f'{seed}_{schedule}']=dict(results=result,per_sequence_sha256=digest(counts),recording_sha256=digest(scores))
    out['reviewer_code_sha256']=digest(Path(__file__))
    (REVIEW/'full_sequence_counts.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':count()
