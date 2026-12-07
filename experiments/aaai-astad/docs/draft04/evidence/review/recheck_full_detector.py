"""Independently determine the source-clock keep set and replay published fold ranks."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from replay import detector, scenarios

EXP=Path(__file__).resolve().parents[4]
BASE=EXP/'docs/draft04/evidence'
COHORT=BASE/'cohort'
PUBLIC=BASE/'detection/full'
ROLES=BASE/'detection/final_catalog_roles.csv'
LOCAL=EXP/'artifacts/draft04/detection/d5a081910531d2d88f46'
REVIEW=BASE/'review'


def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def clock():
    accepted=COHORT/'full_accepted_sequences.csv'; schedule=COHORT/'full_window_schedule.csv'
    rows=pd.read_csv(accepted); roles=pd.read_csv(ROLES).set_index('source_id')
    assert rows.sequence_id.is_unique and not rows.sequence_id.isin(pd.read_csv(COHORT/'sequences.csv').query('quarantined').sequence_id).any()
    pairs=pd.read_csv(COHORT/'reused_recordings.csv'); relations=pd.read_csv(COHORT/'full_related_recordings.csv').join(roles[['cluster_id']],on='source_id')
    assert relations.groupby('series').cluster_id.nunique().eq(1).all()
    for r in pairs.itertuples():
        linked=roles.loc[[r.source_a,r.source_b]]; assert linked.recording_id.nunique()==1 and linked.outer_fold.nunique()==1
    for fold in range(4):
        role=roles[f'role_fold_{fold}']; used=roles[role.isin(['train','reference','test'])]; assert used.groupby('cluster_id')[role.name].nunique().le(1).all()
        tr=roles[role.eq('train')]; assert tr.binary_label.eq(0).all() and tr.groupby('cluster_id')[f'inner_fold_{fold}'].nunique().le(1).all()
    entries=[]
    for r in rows.itertuples():
        path=EXP/r.clock_path; assert digest(path)==r.clock_sha256; s=np.load(path,allow_pickle=False)
        assert len(s)==r.annotated_frames and np.all(np.diff(s)>0)
        maximum=int(np.floor((s[-1]-s[0])*15+1e-6))+1
        for start in range(0,maximum-31,32): entries.append((r.source_id,r.sequence_id,start,s[0]+start/15,r.label))
    keys=['source_id','sequence_id','start_sample']; got=pd.DataFrame(entries,columns=keys+['start_seconds','label'])
    saved=pd.read_csv(schedule).set_index(keys).sort_index(); direct=got.set_index(keys).sort_index()
    pd.testing.assert_index_equal(direct.index,saved.index);np.testing.assert_allclose(direct.start_seconds,saved.start_seconds,rtol=0,atol=1e-9)
    kept=[]; overlaps=0; affected=set()
    for source,grp in got.groupby('source_id'):
        recent=[]; end=-np.inf
        for r in grp.sort_values(['start_seconds','sequence_id','start_sample']).itertuples():
            t=r.start_seconds; recent=[q for q in recent if q[1]>t+1e-7]
            overlaps+=sum(prev[0]!=r.sequence_id for prev in recent)
            recent.append((r.sequence_id,t+32/15))
            if t>=end-1e-7:
                kept.append((source,r.sequence_id,r.start_sample)); end=t+32/15
            else: affected.add(source)
    want=pd.MultiIndex.from_tuples(kept,names=keys).sort_values(); actual=saved[saved.keep_source_clock_disjoint].index
    pd.testing.assert_index_equal(want,actual); assert overlaps==len(pd.read_csv(COHORT/'full_window_intersections.csv'))
    assert set(roles.loc[list(affected)].binary_label)=={1}
    return dict(accepted_sha256=digest(accepted),schedule_sha256=digest(schedule),roles_sha256=digest(ROLES),accepted_intervals=len(rows),uploads=rows.source_id.nunique(),window_count=len(got),normal_windows=int(got.label.eq('normal').sum()),clock_disjoint_windows=len(kept),removed=len(got)-len(kept),cross_sequence_intersections=overlaps,affected_uploads=sorted(affected),duplicate_pairs=len(pairs),linked_series=relations.series.nunique(),actual_recording_ids=roles.loc[rows.source_id.unique()].recording_id.nunique())


def paired(data,endpoint):
    member={'stroke','parkinsons','myopathic','cerebral palsy'}
    df=data.query("challenge=='leg'").copy()
    if endpoint=='focal': df=df[df.binary_label.eq(0)|df.categories.map(lambda s:bool(set(s.split('|'))&member))]
    all_ok=df.groupby('recording_id').support.all(); df=df[df.recording_id.isin(all_ok[all_ok].index)]
    x=df.pivot(index=['outer_fold','binary_label','recording_id','cluster_id'],columns='method',values='score').dropna().reset_index()
    gen=np.random.default_rng(4204); new=np.random.default_rng(4177)
    concordant={k:0. for k in ('both_A','visible','interpolation','own_A','both_X','clean')}; published=np.zeros(2000);independent=np.zeros(5500); counts={};den=0
    for f,part in x.groupby('outer_fold'):
        n=part[part.binary_label.eq(0)]; p=part[part.binary_label.eq(1)]
        k=len(n)*len(p);den+=k;counts[str(f)]=[len(n),len(p)]
        for m in concordant: concordant[m]+=k*roc_auc_score(part.binary_label,part[m])
        C=0
        for sign,col in [(1,'both_A'),(-1,'visible')]:
            delta=p[col].to_numpy()[:,None]-n[col].to_numpy(); C+=sign*((delta>0)+.5*(delta==0))
        for boot,prng,replay in [(published,gen,True),(independent,new,False)]:
            per_class=[]
            for z in (n,p):
                ids,where=np.unique(z.cluster_id,return_inverse=True);num=len(ids)
                if replay: freq=prng.multinomial(num,[1/num]*num,size=len(boot))
                else:
                    draws=prng.integers(num,size=(len(boot),num));freq=np.stack([(draws==i).sum(1) for i in range(num)],axis=1)
                w=freq[:,where];per_class.append(w/w.sum(1,keepdims=True))
            wn,wp=per_class;boot+=k*((wp@C)*wn).sum(1)
    auroc={k:v/den for k,v in concordant.items()}
    return dict(recordings=len(x),groups=x.cluster_id.nunique(),normal=int(x.binary_label.eq(0).sum()),abnormal=int(x.binary_label.eq(1).sum()),fold_normal_abnormal=counts,within_fold_pairs=den,auroc=auroc,delta=auroc['both_A']-auroc['visible'],ci_2000=np.quantile(published/den,[.025,.975]).tolist(),ci_5500=np.quantile(independent/den,[.025,.975]).tolist())


def verify(seed,strict):
    path=PUBLIC/f'seed_{seed}';raw=LOCAL/path.name;result={}
    if not strict:
        result['scenario_replication']=scenarios(path,ROLES)
        result['all_conditions']=detector(path)
    table=path/'clock_disjoint/recording_scores.csv' if strict else raw/'recording_scores.csv'
    records=pd.read_csv(table);assert not records.duplicated(['challenge','recording_id','method']).any()
    result['score_sha256']=digest(table);result['endpoints']={}
    for endpoint in ('focal','broad'):
        out=paired(records,endpoint)
        if strict:
            bulk=json.loads((path/'clock_disjoint/summary.json').read_text());r=next(r for r in bulk['results'] if r['copy_handling']=='combined_copy_uploads' and r['endpoint']==endpoint)
            fields=next(row for row in r['intervals'] if row['comparator']=='visible' and row['metric']=='score')
            exp=[fields['difference'],fields['lower'],fields['upper']]
        else:
            ref=pd.read_csv(raw/'paired_intervals.csv');v=ref.query("endpoint==@endpoint and challenge=='leg' and comparator=='visible' and metric=='score' and stratum=='all'").iloc[0]; exp=[v.difference,v.lower,v.upper]
        np.testing.assert_allclose([out['delta'],*out['ci_2000']],exp,rtol=0,atol=1e-12);result['endpoints'][endpoint]=out
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int);parser.add_argument('--strict',action='store_true');args=parser.parse_args()
    start=time.monotonic();out=verify(args.seed,args.strict) if args.seed else clock()
    out.update(producer=digest(Path(__file__)),seconds=time.monotonic()-start)
    target=(f'full_detector_{args.seed}'+('_strict' if args.strict else '') if args.seed else 'full_clock_and_roles')+'.json'
    (REVIEW/target).write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k in ('endpoints','clock_disjoint_windows','seconds')})
