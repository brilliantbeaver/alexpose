"""Rebuild laboratory angle windows, compare fixed-fit scores, and resample participant pairs."""
import argparse
import hashlib
import json
import platform
import time
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from aaai_gait import draft04_lab as lab
from aaai_gait.external_iteration02 import extract_angles

EXP = Path(__file__).resolve().parents[4]
PUBLIC = EXP / 'docs/draft04/evidence/laboratory'
LOCAL = EXP / 'artifacts/draft04/laboratory'
PREP = LOCAL / 'preparation'
METHODS = ['clean','visible','interpolation','own_A','both_A','both_X']


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def verify_inputs():
    prep=json.loads((PUBLIC/'preparation.json').read_text())
    trials=pd.read_csv(PUBLIC/'trial_inventory.csv')
    metadata=pd.read_csv(PREP/'windows.csv')
    angles=np.load(PREP/'angles.npy')
    for name, expected in prep['inputs'].items():
        assert digest(EXP/name)==expected
    for label, group in trials.groupby('group'):
        path=LOCAL/'input'/f'{label}.zip'
        assert digest(path)==prep['archives'][label]
        with zipfile.ZipFile(path) as archive:
            for row in group.itertuples():
                data=archive.read(row.member)
                p=PREP/'selected'/label/row.participant_id.split(':')[1]/Path(row.member).name
                assert hashlib.sha256(data).hexdigest()==row.sha256==digest(p)
                values,_,_=extract_angles(p)
                saved=metadata[metadata.source_id.eq(row.participant_id)]
                starts=[]
                for k in range(0,len(values)-31,32):
                    w=values[k:k+32]
                    valid=np.isfinite(w.reshape(8,4,6)).all(1)
                    if valid.mean()>=0.75 and min(valid[:4].mean(),valid[4:].mean())>=0.5:
                        starts.append(k)
                assert list(saved.start)==starts
                for r in saved.itertuples():
                    np.testing.assert_array_equal(values[r.start:r.start+32],angles[r.window_index])
    return angles,metadata,dict(archive_sha256=prep['archives'],trials=len(trials),windows=len(angles),eligible=metadata.source_id.nunique(),rejected_trials=int(trials.windows.eq(0).sum()))


def effect(data,matched,seed,draws):
    rng=np.random.default_rng(seed)
    total=0; observed=0.; boot=np.zeros(draws)
    for _,fold in data.groupby('outer_fold'):
        key='pair_id' if matched else 'source_id'
        n,p=[fold[fold.binary_label.eq(k)].sort_values(key) for k in (0,1)]
        if matched:
            assert list(n.pair_id)==list(p.pair_id)
        ki=rng.integers(len(n),size=(draws,len(n)))
        kj=ki if matched else rng.integers(len(p),size=(draws,len(p)))
        cn=np.stack([(ki==j).sum(1) for j in range(len(n))],axis=1)
        cp=np.stack([(kj==j).sum(1) for j in range(len(p))],axis=1)
        for method,mult in [('both_A',1),('visible',-1)]:
            differences=p[method].to_numpy()[:,None]-n[method].to_numpy()
            concordance=(differences>0)+0.5*(differences==0)
            observed+=mult*concordance.sum()
            boot+=mult*((cp@concordance)*cn).sum(1)
        total+=len(n)*len(p)
    return dict(difference=observed/total,interval=np.quantile(boot/total,[0.025,0.975]).tolist(),normal_stroke_comparisons=total,draws=draws,seed=seed)


def run(archive):
    start=time.monotonic(); x,windows,receipt=verify_inputs()
    roles=pd.read_csv(PUBLIC/'participant_roles.csv').set_index('source_id')
    pairs=pd.read_csv(PUBLIC/'historical_matches.csv')
    historical=archive/'age_sex_matched_scores.csv'
    assert digest(historical)=='d808af2474fd850ca640d4e696ca29a9f795273d058f8d15d729e90bdc4ade80'
    pd.testing.assert_frame_equal(pairs,pd.read_csv(historical)[pairs.columns])
    assert pairs.source_id.is_unique and pairs.pair_id.nunique()==45
    joined=pairs.merge(roles[['binary_label','outer_fold']],on=['source_id','outer_fold'],validate='one_to_one')
    assert joined.groupby('pair_id').binary_label.agg(set).map(lambda labels: labels=={0,1}).all()
    assert joined.groupby('pair_id').outer_fold.nunique().eq(1).all()
    receipt.update(historical_matches_sha256=digest(historical),historical_pair_audit_sha256=digest(archive/'age_sex_match_audit.json'),matched_pairs=45,paired_participants=90)
    for seed in (42,73):
        out=PUBLIC/f'seed_{seed}'; summary=json.loads((out/'summary.json').read_text()); rng=np.random.default_rng(877)
        scenario=pd.read_csv(out/'scenario_scores.csv').set_index(['source_id','side','start']).sort_index()
        assert len(scenario)==8*len(roles) and scenario.index.is_unique
        errors=[]; model_hashes={}; perturbed=0; maximum_delta=0.
        for fold in range(4):
            checkpoint=LOCAL/summary['identity']/f'fold_{fold}.joblib'
            model_hashes[checkpoint.name]=digest(checkpoint); predictors,distance=joblib.load(checkpoint)
            assert set(distance.fit_sources)==set(roles[roles[f'role_fold_{fold}'].eq('train')].index)
            assert roles.loc[list(distance.fit_sources)].binary_label.eq(0).all()
            selected=windows.source_id.isin(roles[roles.outer_fold.eq(fold)].index)
            meta=windows.loc[selected].reset_index(drop=True); clean=x[selected].copy()
            for side in (0,1):
                for k in (0,8,16,24):
                    pos=[2+side,4+side]; changed=clean.copy()
                    changed[:,k:k+8,pos] = rng.choice([np.nan,-123.5,321.],size=changed[:,k:k+8,pos].shape)
                    correct=lab.repairs(clean,side,k,predictors); poison=lab.repairs(changed,side,k,predictors)
                    perturbed+=changed[:,k:k+8,pos].size
                    for method in METHODS:
                        v=correct[method]
                        if method!='clean': np.testing.assert_array_equal(v,poison[method])
                        f=np.concatenate([np.nanmedian(v,1),np.nanpercentile(v,75,axis=1)-np.nanpercentile(v,25,axis=1)],axis=1)
                        a=pd.DataFrame(f,index=meta.source_id).groupby(level=0).mean()
                        q=np.where(np.isfinite(a),a,distance.medians)
                        z=(q-distance.scaler.center_)/distance.scaler.scale_-distance.covariance.location_
                        score=np.einsum('ij,jk,ik->i',z,distance.covariance.precision_,z)/12
                        saved=scenario.loc[(a.index,side,k),method].to_numpy()
                        maximum_delta=max(maximum_delta,np.abs(score-saved).max());np.testing.assert_allclose(score,saved,rtol=1e-9)
                        if method in ('clean','visible'): continue
                        delta=(v[:,k:k+8,pos]-clean[:,k:k+8,pos])**2
                        errors.append(pd.DataFrame(dict(source_id=meta.source_id,method=method,sse=np.nansum(delta,axis=(1,2)),coordinates=np.isfinite(delta).sum((1,2)))))
        e=pd.concat(errors).groupby(['source_id','method'])[['sse','coordinates']].sum()
        verified=pd.read_csv(out/'participant_errors.csv').set_index(e.index.names).sort_index(); e=e.sort_index(); np.testing.assert_array_equal(e.sse,verified.sse.astype(np.float32)); np.testing.assert_array_equal(e.coordinates,verified.coordinates)
        result=scenario[METHODS].groupby(level=0).mean().join(roles[['outer_fold','binary_label']]).reset_index()
        result['pair_id']=result.source_id.map(pairs.set_index('source_id').pair_id)
        runs={}
        for name,matched,table in [('effect',False,result),('matched_effect',True,result.dropna(subset='pair_id'))]:
            replay=effect(table,matched,42,2000); new=effect(table,matched,31517,5500)
            np.testing.assert_allclose(replay['interval'],summary[name]['interval'],atol=1e-12)
            assert abs(replay['difference']-summary[name]['difference'])<1e-12
            runs[name]=dict(published=replay,independent=new)
        mean_errors=(e.sse/e.coordinates).rename('mse').reset_index().join(roles.binary_label,on='source_id').groupby(['method','binary_label']).mse.mean().unstack().to_dict('index')
        receipt[str(seed)]=dict(**runs,participant_mean_mse_degrees_squared=mean_errors,scenario_count=len(scenario),maximum_abs_score_discrepancy=float(maximum_delta),poisoned_hidden_angle_samples=perturbed,checkpoints=model_hashes)
    receipt.update(seconds=time.monotonic()-start,python=platform.python_version(),producer=digest(Path(__file__)))
    (PUBLIC.parent/'review/full_laboratory_replay.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(receipt['42']['effect'], receipt['42']['matched_effect'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('archive',type=Path)
    run(parser.parse_args().archive)
