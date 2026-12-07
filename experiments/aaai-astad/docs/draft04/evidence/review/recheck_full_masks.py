"""Audit full normal windows, target support, held-out losses and paired bank contrasts."""
import hashlib
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from aaai_gait.draft04_detector_windows import materialize
from aaai_gait.draft04_masks import JOINT_INDICES, evaluation_banks
from aaai_gait.retained_prediction import build_features, patches

EXP=Path(__file__).resolve().parents[4]
BASE=EXP/'docs/draft04/evidence'
PUBLIC=BASE/'prediction/full'
RUN='1efe49eb061c780c78f9'
LOCAL=EXP/'artifacts/draft04/prediction'/RUN
JOINTS=np.asarray(JOINT_INDICES)


def digest(path):
    with path.open('rb') as fp: return hashlib.file_digest(fp,'sha256').hexdigest()


def check_source_rows(x,meta,banks,roles,seed,fold,saved,cov):
    target=roles[roles[f'role_fold_{fold}'].eq('test')].index
    take=meta.source_id.isin(target); win=meta.loc[take].reset_index(drop=True); pts=patches(x[take]); valid=np.isfinite(pts).all(2).reshape(-1,8,16)
    models=joblib.load(LOCAL/f'seed_{seed}_fold_{fold}.joblib')
    eligible={}; max_abs=0.; n_rows=0
    for name,bank in banks.items():
        data=[]
        for draw,(mask,targets) in enumerate(zip(bank.hidden,bank.targets)):
            visible=valid&~mask.reshape(8,16)
            for token in np.flatnonzero(targets):
                ti,slot=divmod(int(token),16);joint=JOINTS[slot]
                if joint not in range(25,33):continue
                use=valid[:,ti,slot].copy()
                if name=='scattered':
                    use &= visible[:,:,slot].sum(1)>=2
                else:
                    for side in (0,1): use &= visible[:,:,6+side::2].any(axis=2).sum(1)>=2
                w=np.flatnonzero(use)
                if not len(w): continue
                data.append(pd.DataFrame(dict(window=w,joint=joint,patch=ti,token=token,draw=draw)))
        data=pd.concat(data,ignore_index=True)
        for policy in ('A','X'):
            values=[]
            for i in range(0,len(data),512):
                part=data.iloc[i:i+512]; w=part.window.to_numpy(); draws=part.draw.to_numpy();t=part.token.to_numpy()
                args=build_features(pts[w],bank.hidden[draws],t)
                np.testing.assert_array_equal(args.target,pts[w,t]); pred=models[policy].predict_features(args)
                values.append(np.stack([np.square(pred[j]-args.target).mean(1) for j in ('base','own','both')],axis=1))
            fields=['loss_base','loss_own','loss_both']
            rows=data.copy();rows[fields]=np.concatenate(values)
            uniq=rows.groupby(['window','joint','patch'])[fields].mean().reset_index().join(win[['source_id','sequence_id']],on='window')
            coverage=uniq.groupby(['source_id','joint']).size().rename('distinct_patches')
            # The ledger excludes overlapping accepted sequences and uses disjoint 32-frame windows.
            observed=cov.query('seed==@seed and outer_fold==@fold and bank==@name and policy==@policy').set_index(['source_id','joint']).sort_index()
            pd.testing.assert_series_equal(coverage,observed.distinct_patches,check_dtype=False)
            complete=coverage.unstack('joint').reindex(columns=range(25,33)).fillna(0).min(1)>=4
            eligible[name]=list(complete[complete].index)
            av=uniq.groupby(['source_id','sequence_id','joint','window'])[fields].mean().groupby(level=[0,1,2]).mean().groupby(level=[0,2]).mean().groupby(level=0).mean().loc[eligible[name]]
            stored=saved.query('seed==@seed and outer_fold==@fold and bank==@name and policy==@policy').set_index('source_id')[fields].sort_index()
            pd.testing.assert_index_equal(av.index,stored.index)
            max_abs=max(max_abs,float(np.abs(av-stored).to_numpy().max()))
            np.testing.assert_allclose(av,stored,rtol=3e-6,atol=1e-9)
            n_rows+=len(stored)
    return eligible,max_abs,n_rows


def paired(seed,loss,reported):
    d=loss[loss.seed.eq(seed)].pivot(index=['outer_fold','cluster_id','source_id'],columns=['bank','policy'],values='loss_both')
    frame=pd.DataFrame({b:d[(b,'X')]-d[(b,'A')] for b in ['grouped','exchanged','scattered']}).dropna()
    frame['grouped_minus_exchanged']=frame.grouped-frame.exchanged
    frame['grouped_minus_scattered']=frame.grouped-frame.scattered
    result=frame.mean().to_frame(name='observed'); folds={}
    for source_seed,n_rep in [(42,2000),(1389,5500)]:
        rng=np.random.default_rng(source_seed); sampled=np.zeros((n_rep,5))
        for fold,part in frame.groupby(level='outer_fold'):
            clusters=part.index.get_level_values('cluster_id').unique().sort_values(); folds[str(fold)]=len(part)
            selected=rng.integers(len(clusters),size=(n_rep,len(clusters)))
            freq=np.stack([(selected==j).sum(1) for j in range(len(clusters))],axis=1)
            membership=(clusters.to_numpy()[:,None]==part.index.get_level_values('cluster_id').to_numpy()[None,:]).astype(int)
            weights=freq@membership;sampled+=(len(part)/len(frame))*(weights@part.to_numpy())/weights.sum(1)[:,None]
        result[[f'lower_{source_seed}',f'upper_{source_seed}']]=np.quantile(sampled,[0.025,0.975],axis=0).T
    r=reported[reported.seed.eq(seed)].set_index('contrast').loc[result.index]; np.testing.assert_allclose(result[['observed','lower_42','upper_42']],r[['mse_difference','ci_low','ci_high']],rtol=1e-12,atol=1e-14)
    return dict(n_common=len(frame),common_per_fold=folds,common_clusters=frame.index.get_level_values('cluster_id').nunique(),contrasts=result.T.to_dict())


def run():
    start=time.monotonic(); info=json.loads((PUBLIC/'new_run.json').read_text())
    assert info['run_id']==RUN
    for key,d in info['output_hashes'].items(): assert digest(LOCAL/key)==d
    for key,d in info['published'].items(): assert digest(PUBLIC/key)==d
    accepted=BASE/'cohort/full_accepted_normal_sequences.csv';rolefile=BASE/'detection/reviewed_normal_roles.csv'
    assert digest(accepted)==info['accepted_sha256'] and digest(rolefile)==info['roles_sha256']
    registry=pd.read_csv(rolefile).set_index('source_id'); ann=pd.read_csv(BASE/'cohort/sequences.csv').set_index('sequence_id'); seq=pd.read_csv(accepted)
    assert seq.label.eq('normal').all() and seq.sequence_id.is_unique and not ann.loc[seq.sequence_id].quarantined.any()
    for source, part in seq.groupby('source_id'):
        frame=ann.loc[part.sequence_id].sort_values('first_frame'); assert (frame.last_frame.iloc[:-1].to_numpy()<frame.first_frame.iloc[1:].to_numpy()).all()
    for f in range(4):
        used=registry[registry[f'role_fold_{f}'].isin(['train','reference','test'])];assert used.groupby('cluster_id')[f'role_fold_{f}'].nunique().max()==1
    windows,meta=materialize(accepted);x=np.stack([w.coordinates() for w in windows]); assert len(windows)==info['windows']
    valid=np.isfinite(x).all(-1).reshape(-1,8,4,16).all(2)
    fit=valid[:,:,8:].any((1,2)) & (valid[:,:,6::2].any(2).sum(1)>=2)&(valid[:,:,7::2].any(2).sum(1)>=2)
    table=pd.read_csv(PUBLIC/'new_normal_roles.csv'); audit=[]
    for r in table.itertuples():
        rows=registry[registry[f'role_fold_{r.outer_fold}'].eq(r.role)];available=meta.loc[fit,'source_id'] if r.role=='train' else meta.source_id
        ids=set(rows.index)&set(available);assert len(rows)==r.declared and len(ids)==r.available
        audit.append(dict(outer_fold=r.outer_fold,role=r.role,declared=len(rows),observed=len(ids)))
    banks=evaluation_banks(); ix=np.arange(16)
    for left,right in [(27,28),(31,32)]:
        a,b=[list(JOINTS).index(j) for j in [left,right]];ix[a],ix[b]=ix[b],ix[a]
    for kind in ['hidden','targets']:
        a=getattr(banks['grouped'],kind).reshape(-1,8,16)
        b=getattr(banks['exchanged'],kind).reshape(-1,8,16)
        np.testing.assert_array_equal(b,a[:,:,ix]); assert (a.sum((1,2))==(64 if kind=='hidden' else 8)).all()
    loss=pd.read_csv(PUBLIC/'new_normal_source_losses.csv');cov=pd.read_csv(PUBLIC/'new_target_coverage.csv'); contrast=pd.read_csv(PUBLIC/'new_paired_effects.csv')
    summary={}; max_abs=0; nr=0
    for seed in (42,1042):
        by_bank={name:[] for name in banks}
        for fold in range(4):
            eligible,delta,count=check_source_rows(x,meta,banks,registry,seed,fold,loss,cov);max_abs=max(max_abs,delta);nr+=count
            for bank,ids in eligible.items(): by_bank[bank].extend(ids)
        summary[str(seed)]=paired(seed,loss,contrast)
        summary[str(seed)]['eligible_by_bank']={b:len(ids) for b,ids in by_bank.items()}
        summary[str(seed)]['excluded_from_common']=sorted(set(meta.source_id)-set.intersection(*(set(ids) for ids in by_bank.values())))
    out=dict(run=RUN,accepted_normal_sequences=len(seq),accepted_normal_sources=seq.source_id.nunique(),windows=len(x),windows_with_any_coordinates=int(np.isfinite(x).any((1,2,3)).sum()),fit_eligible_windows=int(fit.sum()),usable_fitting_sources=meta.loc[fit].source_id.nunique(),overlaps_in_accepted_intervals=0,role_counts=audit,checkpoint_source_bank_policy_rows=nr,max_abs_checkpoint_source_mean_loss_discrepancy=max_abs,contrast=summary,output_sha256=digest(PUBLIC/'new_run.json'),review_producer=digest(Path(__file__)),python=platform.python_version(),seconds=time.monotonic()-start)
    (BASE/'review/full_mask_replay.json').write_text(json.dumps(out,indent=2)+'\n');print(out)

if __name__=='__main__':run()
