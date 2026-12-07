"""Freeze inputs and code, then fit laboratory models independently of GAVD."""
from pathlib import Path
import json
import hashlib
import time
import platform
import argparse
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from draft04_lab_prepare import BASE,PREP,OUT,sha
from aaai_gait import draft04_lab as lab
from aaai_gait.external_iteration02 import subset
from aaai_gait.iteration_scoring import NormalDistance,ranking_metrics
from aaai_gait.retained_prediction import select_correction_recipe

METHODS=('clean','visible','interpolation','own_A','both_A','both_X')


def execute(seed):
    start=time.perf_counter()
    x=np.load(PREP/'angles.npy')
    meta=pd.read_csv(PREP/'windows.csv')
    roles=pd.read_csv(OUT/'participant_roles.csv')
    pairs=pd.read_csv(OUT/'historical_matches.csv')
    prep=json.loads((OUT/'preparation.json').read_text())
    for path,h in prep['inputs'].items():
        assert sha(BASE/path)==h
    identity=dict(inputs=prep['inputs'],code={p.name:sha(p) for p in [Path(__file__),Path(lab.__file__),*(BASE/'aaai_gait'/n for n in ['external_iteration02.py','retained_prediction.py','iteration_scoring.py'])]},seed=seed,methods=METHODS,
                  primary='both_A minus visible, eight scenarios then participant, weighted within-fold AUROC',draws=512,
                  matched='historical same-sex and within-five-year matched pairs, no rematching',bootstrap='2000 shared draws stratified by fold and class, matched pairs together for sensitivity',normal_selection='three grouped inner folds, mean MSE on four hidden angle tokens in all eight challenges')
    tag=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    run=PREP.parent/tag
    run.mkdir(parents=True,exist_ok=True)
    (run/'freeze.json').write_text(json.dumps(identity,indent=2)+'\n')
    records=[]
    losses=[]
    recipes=[]
    clean=lab.descriptors(x,meta)
    for fold in range(4):
        role=roles[f'role_fold_{fold}']
        train=roles[role.eq('train')]
        test=roles[role.eq('test')]
        inner=f'inner_fold_{fold}'
        fit_x,fit_meta=subset(x,meta,train.source_id)
        sx,sm=subset(x,meta,test.source_id)
        distance=NormalDistance.fit(clean,train.source_id)
        models={}
        for policy in ('A','X'):
            valid=[]
            for i in range(3):
                tx,tm=subset(x,meta,train.loc[train[inner].ne(i),'source_id'])
                vx,vm=subset(x,meta,train.loc[train[inner].eq(i),'source_id'])
                model=lab.fit(tx,tm,seed+100*fold+i,policy=='X')
                valid.append(lab.validation(model,vx,vm,i,policy))
            recipe=select_correction_recipe(pd.concat(valid),policy)
            recipes.append(dict(seed=seed,fold=fold,**recipe))
            models[policy]=lab.fit(fit_x,fit_meta,seed+100*fold+99,policy=='X'),recipe
        joblib.dump((models,distance),run/f'fold_{fold}.joblib')
        for side in range(2):
            for k in (0,8,16,24):
                results=lab.repairs(sx,side,k,models)
                table=test[['source_id','binary_label','outer_fold']].set_index('source_id').copy()
                for method in METHODS:
                    desc=lab.descriptors(results[method],sm)
                    table[method]=distance.score(desc)
                    table[method+'_fallback']=desc.isna().sum(axis=1)
                table['observed']=table.visible_fallback.lt(12)
                records.append(table.reset_index().assign(side=side,start=k))
                js=[2+side,4+side]
                for method in ('interpolation','own_A','both_A','both_X'):
                    error=(results[method][:,k:k+8,js]-sx[:,k:k+8,js])**2
                    sums=np.nansum(error,axis=(1,2))
                    counts=np.isfinite(error).sum(axis=(1,2))
                    losses.append(pd.DataFrame(dict(source_id=sm.source_id,method=method,side=side,start=k,window_start=sm.start,sse=sums,coordinates=counts)))
        print(f'Laboratory fold {fold} complete',flush=True)
    scores=pd.concat(records)
    assert scores.groupby('source_id').size().eq(8).all()
    supported=scores.groupby('source_id')['observed'].all()
    aggregate=scores[scores.source_id.isin(supported[supported].index)].groupby(['source_id','binary_label','outer_fold'])[list(METHODS)].mean().reset_index()
    matched=aggregate.merge(pairs,on=['source_id','outer_fold'],validate='one_to_one')
    assert len(matched)==len(pairs)
    loss=pd.concat(losses).merge(roles[['source_id','outer_fold','binary_label']],on='source_id',validate='many_to_one')
    participant=loss.groupby(['source_id','outer_fold','binary_label','method'])[['sse','coordinates']].sum().reset_index()
    participant['mse_deg2']=participant.sse/participant.coordinates.replace(0,np.nan)
    summary=dict(identity=tag,python=platform.python_version(),seconds=time.perf_counter()-start,seed=seed,windows=len(x),eligible=len(roles),
                 test=len(aggregate),excluded=int((~supported).sum()),demographic_pairs=matched.pair_id.nunique(),mse=participant.groupby(['binary_label','method']).mse_deg2.mean().unstack().to_dict(),
                 metrics={m:ranking_metrics(aggregate,m) for m in METHODS},effect=lab.bootstrap(aggregate),matched_metrics={m:ranking_metrics(matched,m) for m in METHODS},matched_effect=lab.bootstrap(matched,True))
    target=OUT/f'seed_{seed}'
    target.mkdir(exist_ok=True)
    for name,frame in [('participant_scores',aggregate),('scenario_scores',scores),('participant_errors',participant)]:
        frame.to_csv(target/f'{name}.csv',index=False)
    for name,value in [('summary',summary),('freeze',identity),('selection',recipes)]:
        (target/f'{name}.json').write_text(json.dumps(value,indent=2)+'\n')
    print(tag,summary['effect'])


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--seed',type=int,default=42)
    with threadpool_limits(limits=1):
        execute(arg.parse_args().seed)
