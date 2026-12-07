"""Read annotated CSVs, paired scores and frozen predictions as a non-author reviewer."""
from pathlib import Path
from dataclasses import replace
import argparse
import csv
import json
import hashlib
import time
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import roc_auc_score,average_precision_score
from aaai_gait.draft04_detector_windows import materialize,SCENARIOS,footprint
from aaai_gait.draft04_detector import repair_batch
from aaai_gait.iteration_scoring import local_movement_features

EXP=Path(__file__).resolve().parents[4]
ROOT=EXP.parents[1]
E=EXP/'docs/draft04/evidence'
DES=E/'review'
SCRATCH=EXP/'artifacts/draft04/independent_review'
HASHES={}
FOLDERS=['normal','abnormal','antalgic','cerebral palsy','exercise','inebriated','myopathic','parkinsons','pregnant','prosthetic','stroke','style']
FOCAL=['normal','parkinsons','stroke','cerebral palsy','myopathic']


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    HASHES[str(path.relative_to(EXP))]=file_hash(path)
    return pd.read_csv(path)


def auroc(d,method):
    result=den=0
    for _,r in d.groupby('outer_fold'):
        p=r.binary_label.sum()
        k=p*(len(r)-p)
        result+=k*roc_auc_score(r.binary_label,r[method])
        den+=k
    return result/den


def inventory():
    stats={}
    allids=set();focus=set();expected=set(); hashes=[]
    for folder in FOLDERS:
        sources=set();n=0
        for f in sorted((ROOT/'data/gavd'/folder).glob('*.csv')):
            with f.open() as inp:
                rows=list(csv.DictReader(inp))
            assert {r['seq'] for r in rows}=={f.stem}
            ids={r['id'] for r in rows}
            assert len(ids)==1
            sources.update(ids);n+=1
            hashes.append((str(f.relative_to(ROOT)),file_hash(f)))
            assert f.stem not in expected
            expected.add(f.stem)
        stats[folder]=[len(sources),n]
        allids.update(sources)
        if folder in FOCAL:focus.update(sources)
    assert len(allids)==348 and len(expected)==1874 and len(focus)==103
    assert sum(stats[f][1] for f in FOCAL)==666
    ledger=read(E/'cohort/sequences.csv')
    assert set(ledger.sequence_id)==expected
    assert (sum(ledger.quarantined),set(ledger[ledger.quarantined].source_id))==(4,{'2LbERGI34lA'})
    return dict(catalog=[len(allids),len(expected)],focal=[len(focus),666],by_folder=stats,annotation_hash=hashlib.sha256(json.dumps(hashes).encode()).hexdigest())


def archived():
    x=read(E/'prediction/archived_normal_losses.csv')
    result={}
    for bank in ['E_leg','U']:
        pol=x[x.bank.eq(bank)].pivot(index=['source_id','outer_fold'],columns='policy',values=['loss_both','loss_own'])
        y=pol.loc[:,('loss_both','U')]
        own=pol.loc[:,('loss_own','U')]
        a=pol.loc[:,('loss_both','A')]
        result[bank]=dict(recordings=len(pol),both_vs_own=1-y.mean()/own.mean(),anatomical_vs_uniform=1-a.mean()/y.mean(),anatomical_wins=int((a<y).sum()))
    for k in ['angles','video']:
        hist=read(E/f'historical/{k}_scores.csv')
        hist=hist[hist.focal_eligible]
        result[k]=dict(n=len(hist),M=auroc(hist,'M'),S=auroc(hist,'S'))
    lab=read(EXP/'docs/draft03/advisory/completion_audit_v1/external_normal_participant_losses.csv')
    result['lab_completion']=dict(n=len(lab),wins=int((lab.loss_both<lab.loss_own).sum()),relative=1-lab.loss_both.mean()/lab.loss_own.mean())
    return result


def roles(rolefile):
    r=read(rolefile)
    assert r.source_id.is_unique
    for f in range(4):
        role=f'role_fold_{f}'
        used=r[r[role].isin(['train','reference','test'])]
        assert used.groupby('cluster_id')[role].nunique().max()==1
        tr=r[r[f'role_fold_{f}']=='train']
        assert tr.binary_label.eq(0).all()
        assert tr.groupby('cluster_id')[f'inner_fold_{f}'].nunique().max()==1
    assert r.groupby('recording_id').cluster_id.nunique().max()==1
    associations='full_related_recordings.csv' if rolefile.name.startswith('reviewed') else 'related_recordings.csv'
    assoc=read(E/'cohort'/associations).merge(r,on='source_id',validate='many_to_one')
    assert assoc.groupby('series').cluster_id.nunique().max()==1
    duplicates=r[r.recording_id.duplicated(False)]
    if rolefile.name.startswith('reviewed'):
        pair=r.set_index('source_id').loc[['_Wn9oYGpRdM','t1IkEAkBSz4']]
        assert pair.recording_id.nunique()==1 and list(pair.outer_fold)==[1,1]
    return dict(source_count=len(r),cluster_count=r.cluster_id.nunique(),known_duplicate_uploads=duplicates.source_id.tolist(),related_groups=assoc.series.nunique())


def detector(path):
    out={}
    data=read(path/'recording_scores.csv')
    a=data[data.challenge.eq('leg')]
    report=read(path/'all_ranking_metrics.csv').query("challenge=='leg' and stratum=='all' and score=='score'")
    for condition in FOCAL[1:]+['focal','broad']:
        incl=a if condition=='broad' else a[a.binary_label.eq(0)|a.categories.map(lambda s:bool(set(s.split('|'))&set(FOCAL[1:] if condition=='focal' else [condition])))]
        ids=incl.groupby('recording_id').support.all()
        incl=incl[incl.recording_id.isin(ids[ids].index)]
        w=incl.pivot(index=['recording_id','cluster_id','outer_fold','binary_label'],columns='method',values='score').dropna().reset_index()
        normal=int(w.binary_label.eq(0).sum());positive=len(w)-normal
        result={}
        for m in ['visible','both_A','interpolation','own_A','both_X','clean']:
            if m not in w or not w.groupby('outer_fold').binary_label.nunique().eq(2).all() or w.outer_fold.nunique()!=4:continue
            u=auroc(w,m)
            ap=np.mean([average_precision_score(g.binary_label,g[m]) for _,g in w.groupby('outer_fold')])
            y=report[(report.endpoint==condition)&(report.method==m)].iloc[0]
            assert abs(y.auroc-u)<1e-10 and abs(y.average_precision-ap)<1e-10 and y.normals==normal and y.abnormal==positive
            result[m]=u
        out[condition]=dict(normals=normal,abnormal=positive,metrics=result)
        if condition=='focal' and 'both_A' in result:
            # A fresh direct resampling implementation uses an independent seed, exact ties, and fixed original pair weights.
            rng=np.random.default_rng(1371)
            draws=np.zeros(4500)
            total=0
            for _,g in w.groupby('outer_fold'):
                by=[g[g.binary_label.eq(k)].sort_values('recording_id') for k in (0,1)]
                keys=[d.cluster_id.unique() for d in by]
                expand=[np.array([(d.cluster_id==k).to_numpy(float) for k in kk]) for d,kk in zip(by,keys)]
                weights=[]
                for groups,rr in zip(keys,expand):
                    picked=rng.integers(len(groups),size=(len(draws),len(groups)))
                    freq=np.stack([(picked==j).sum(axis=1) for j in range(len(groups))],axis=1)
                    ow=freq@rr
                    weights.append(ow/ow.sum(axis=1,keepdims=True))
                def pair(m):
                    d=by[1][m].to_numpy()[:,None]-by[0][m].to_numpy()
                    return (d>0)+.5*(d==0)
                n=len(by[0])*len(by[1]);total+=n
                draws+=n*((weights[1]@(pair('both_A')-pair('visible')))*weights[0]).sum(axis=1)
            out[condition].update(delta=result['both_A']-result['visible'],independent_ci=np.quantile(draws/total,[.025,.975]).tolist(),bootstrap_seed=1371,bootstrap_draws=len(draws))
    return out


def scenarios(path, rolefile):
    """Rebuild every recording score from its actual eight scenarios and check output identity."""
    run_file=path/'run.json'
    run=json.loads(run_file.read_text())
    HASHES[str(run_file.relative_to(EXP))]=file_hash(run_file)
    actual=EXP/'artifacts/draft04/detection'/run['identity']/path.name
    for name,digest in run['outputs'].items():
        assert file_hash(actual/name)==digest, name
    inputs=read(actual/'scenario_scores.csv')
    registry=read(rolefile).set_index('source_id')
    inputs['recording_id']=inputs.source_id.map(registry.recording_id)
    inputs['scenario']=list(zip(inputs.side,inputs.start))
    expected={(side,start) for side in ('left','right') for start in (0,8,16,24)}
    found=[]
    for (challenge,recording,method),group in inputs.groupby(['challenge','recording_id','method']):
        assert group.groupby('source_id').scenario.agg(set).map(lambda pairs:pairs==expected).all()
        assert not group.duplicated(['source_id','scenario']).any()
        found.append(dict(challenge=challenge,recording_id=recording,method=method,
                          score=np.mean(group.score.to_numpy()),support=all(group.observable_support),
                          available_score=np.mean(group.available_score.to_numpy()),
                          imputed_fraction=group.imputed_descriptors.mean()/16,filled_fraction=group.filled_fraction.mean(),
                          upload_count=group.source_id.nunique()))
    key=['challenge','recording_id','method']
    regenerated=pd.DataFrame(found).set_index(key).sort_index()
    frozen=read(path/'recording_scores.csv').set_index(key).sort_index().loc[:,regenerated.columns]
    pd.testing.assert_frame_equal(regenerated,frozen,check_dtype=False,rtol=1e-12,atol=1e-12)
    return dict(run=run['identity'],scenario_rows=len(inputs),recording_methods=len(regenerated),
                recordings=inputs.recording_id.nunique(),verified_run_outputs=len(run['outputs']))


def prediction(path):
    x=read(path/'new_normal_source_losses.csv')
    expect=read(path/'new_paired_effects.csv')
    result={}
    for seed,part in x.groupby('seed'):
        d=part.pivot(index=['outer_fold','cluster_id','source_id'],columns=['bank','policy'],values='loss_both')
        differences=pd.DataFrame({b:d[b,'X']-d[b,'A'] for b in ('grouped','scattered','exchanged')}).dropna()
        differences['grouped_minus_exchanged']=differences.grouped-differences.exchanged
        means=differences.mean()
        for k,v in means.items():
            line=expect[(expect.seed==seed)&(expect.contrast==k)].iloc[0]
            assert abs(line.mse_difference-v)<1e-12 and line.n_recordings==len(differences)
        result[str(seed)]=dict(n=len(differences),contrasts=means.to_dict())
    return result


def laboratory():
    result={}
    for seed in (42,73):
        path=E/f'laboratory/seed_{seed}'
        d=read(path/'scenario_scores.csv')
        assert d.groupby('source_id').size().eq(8).all() and not d.duplicated(['source_id','side','start']).any()
        methods=['visible','clean','interpolation','own_A','both_A','both_X']
        p=d.groupby(['source_id','outer_fold','binary_label'])[methods].mean().reset_index()
        saved=read(path/'participant_scores.csv').set_index('source_id').sort_index()
        np.testing.assert_allclose(p.set_index('source_id').sort_index()[methods],saved[methods],rtol=1e-12)
        matches=read(E/'laboratory/historical_matches.csv')
        assert matches.groupby('pair_id').size().eq(2).all()
        eligible=p.merge(matches,on=['source_id','outer_fold'])
        result[str(seed)]=dict(participants=len(p),auroc={m:auroc(p,m) for m in methods},matched_participants=len(eligible),matched_difference=auroc(eligible,'both_A')-auroc(eligible,'visible'))
    return result


def invariance(accepted,model_dir,rolefile):
    rows=read(accepted)
    w,meta=materialize(accepted)
    roles=read(rolefile).set_index('source_id')
    rng=np.random.default_rng(49421)
    total=changed=naturally_missing=methods=outside=0
    for fold in range(4):
        model=joblib.load(model_dir/f'seed_42_fold_{fold}.joblib')
        index=np.flatnonzero(meta.source_id.map(roles.outer_fold).eq(fold).to_numpy())
        if len(index)>32:index=rng.choice(index,32,replace=False)
        windows=[w[i] for i in index]
        for side,start in SCENARIOS:
            mask=footprint(side,start);clean=np.stack([v.coordinates(side,start) for v in windows])
            noisy=[]
            for v in windows:
                inside=((v.times-v.start_seconds)*15>=start-1e-7)&((v.times-v.start_seconds)*15<start+8-1e-7)
                choice=np.ix_(inside,mask.any(axis=0))
                xy=v.xy.copy(); confidence=v.confidence.copy()
                hxy=xy[choice].copy()
                naturally_missing+=(~np.isfinite(hxy).all(axis=-1)|(confidence[choice]<.5)).sum()
                # Change originally missing to valid, valid to missing, and replace finite values.
                xy[choice]=rng.uniform(0,1,hxy.shape)*[v.width-1,v.height-1]
                confidence[choice]=rng.choice([np.nan,0.,.49999,.5,1.],size=confidence[choice].shape)
                changed+=int(hxy.shape[0]*hxy.shape[1])
                noisy.append(replace(v,xy=xy,confidence=confidence).coordinates(side,start))
            altered=np.stack(noisy)
            np.testing.assert_array_equal(clean,altered)
            originals=repair_batch(clean,mask,model);after=repair_batch(altered,mask,model)
            for method,value in originals.items():
                np.testing.assert_array_equal(value,after[method])
                np.testing.assert_array_equal(value[:,~mask],clean[:,~mask])
                np.testing.assert_array_equal(local_movement_features(value)[0],local_movement_features(after[method])[0])
                methods+=len(windows);outside+=value[:,~mask].size
            total+=len(windows)
    return dict(accepted_sequences=len(rows),windows=len(w),window_scenarios=total,changed_hidden_joint_frames=int(changed),originally_missing_or_low_confidence=int(naturally_missing),method_scenarios=methods,coordinates_outside_mask_checked=outside)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--detection',default='detection/reduced_focal/seed_42')
    ap.add_argument('--roles',default='detection/catalog_roles.csv')
    ap.add_argument('--accepted',default='cohort/accepted_focal_sequences.csv')
    ap.add_argument('--prediction',default='prediction')
    ap.add_argument('--models',default='935694c8bfb9716ba016')
    ap.add_argument('--label',default='reduced')
    args=ap.parse_args()
    start=time.monotonic()
    report=dict(inventory=inventory(),roles=roles(E/args.roles),archives=archived(),laboratory=laboratory(),video=detector(E/args.detection),scenario_replication=scenarios(E/args.detection,E/args.roles),completion=prediction(E/args.prediction),invariance=invariance(E/args.accepted,EXP/'artifacts/draft04/prediction'/args.models,E/args.roles))
    report.update(input_hashes=HASHES,producer=file_hash(Path(__file__)),seconds=time.monotonic()-start)
    (DES/f'{args.label}_independent_replay.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='input_hashes'},indent=2))
if __name__=='__main__':main()
