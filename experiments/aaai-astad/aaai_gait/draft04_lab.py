"""Laboratory repair on six synchronized angles. Each call sees a single scenario."""
import numpy as np
import pandas as pd
from .external_iteration02 import ANGLES, angle_patches, permitted_features, selected_predictions
from .retained_prediction import RidgeStats


def training_masks(draws, seed, exchanged):
    rng = np.random.default_rng(seed)
    masks = np.zeros((draws,8,6),bool)
    for m in masks:
        time = 2*rng.integers(4)
        side = rng.integers(2)
        joints = 2*rng.choice(3,2,replace=False)+side
        m[time:time+2,joints] = True
        m.flat[rng.choice(np.flatnonzero(~m),20,replace=False)] = True
    if exchanged:
        masks = masks[:,:,[0,1,2,3,5,4]]
    return masks.reshape(-1,48)


def fit(x, meta, seed, exchanged, draws=512):
    if set(meta.label) != {'normal'}:
        raise ValueError('Training requires fitting healthy participants')
    ids=meta.source_id.to_numpy()
    sources=np.unique(ids)
    rng=np.random.default_rng(seed)
    order=np.concatenate([rng.permutation(sources) for _ in range(1+draws//len(sources))])[:draws]
    wi=np.array([rng.choice(np.flatnonzero(ids==p)) for p in order])
    masks=training_masks(draws,seed+100000,exchanged)
    row,token=np.nonzero(masks)
    f=permitted_features(angle_patches(x)[wi[row]],masks[row],token)
    use=f.pop('eligible')
    f={k:v[use] for k,v in f.items()}
    key=pd.MultiIndex.from_arrays([ids[wi[row[use]]],token[use]%6])
    counts=pd.Series(1,index=key).groupby(level=[0,1]).sum()
    if len(counts)!=6*len(sources):
        raise ValueError('Training angle coverage')
    w=len(key)/(len(counts)*counts.reindex(key).to_numpy())
    base_stats=RidgeStats(36,outputs=4)
    base_stats.add(f['own'],f['target'],w)
    base=base_stats.fit(1.)
    residual=f['target']-base.predict(f['own'])
    grid={}
    for branch in ('own','both'):
        s=RidgeStats(72,outputs=4)
        s.add(f[branch+'_residual'],residual,w)
        grid[branch]={alpha:s.fit(alpha) for alpha in (.1,1.,10.)}
    return dict(base=base,grid=grid)


def challenge(x,side,start):
    """Split answers from inputs. Eligibility for repair uses visible context only."""
    if side not in (0,1) or start not in (0,8,16,24):
        raise ValueError('Unknown challenge')
    clean=np.asarray(x)
    shown=clean.copy()
    joints=np.array([2+side,4+side])
    shown[:,start:start+8,joints]=np.nan
    mask=np.zeros((8,6),bool)
    mask[start//4:start//4+2,joints]=True
    wi=np.repeat(np.arange(len(clean)),mask.sum())
    target=np.tile(np.flatnonzero(mask),len(clean))
    p=angle_patches(shown)
    # The existing training helper checks complete targets. A constant at each
    # explicitly masked position makes that check independent of its answer.
    p[:,mask.ravel(),:]=0.
    f=permitted_features(p[wi],np.broadcast_to(mask.ravel(),(len(wi),48)),target)
    f.pop('target')
    return shown,wi,target,f


def validation(models,x,meta,fold,policy):
    records=[]
    for side in range(2):
        for start in (0,8,16,24):
            _,wi,targets,f=challenge(x,side,start)
            answers=angle_patches(x)[wi,targets]
            use=f['eligible'] & np.isfinite(answers).all(1)
            base=models['base'].predict(f['own'][use])
            candidates=[('base',0.,1.,base)]
            for branch in ('own','both'):
                for alpha,model in models['grid'][branch].items():
                    extra=model.predict(f[branch+'_residual'][use])
                    candidates.extend((branch,alpha,g,base+g*extra) for g in (0.,.5,1.))
            for branch,alpha,g,pred in candidates:
                error=np.square(pred-answers[use]).mean(1)
                records.append(pd.DataFrame(dict(source_id=meta.source_id.to_numpy()[wi[use]],branch=branch,regularization=alpha,multiplier=g,loss=error)))
    rows=pd.concat(records).groupby(['source_id','branch','regularization','multiplier']).loss.mean().reset_index()
    return rows.assign(inner_fold=fold,policy=policy)


def repairs(x,side,start,solutions):
    shown,wi,targets,f=challenge(x,side,start)
    result={'visible':shown,'clean':x}
    interp=shown.copy()
    for n in range(len(x)):
        for j in (2+side,4+side):
            before=np.flatnonzero(np.isfinite(shown[n,:start,j]))
            after=np.flatnonzero(np.isfinite(shown[n,start+8:,j]))+start+8
            if len(before) and len(after):
                a,b=before[-1],after[0]
                interp[n,start:start+8,j]=np.interp(np.arange(start,start+8),[a,b],shown[n,[a,b],j])
    result['interpolation']=interp
    for policy,(models,recipe) in solutions.items():
        pred=selected_predictions(models,recipe,f)
        for branch in (('own','both') if policy=='A' else ('both',)):
            r=shown.copy()
            use=f['eligible']
            times=(targets[use]//6)*4
            for t in range(4):
                r[wi[use],times+t,targets[use]%6]=pred[branch][use,t]
            result[branch+'_'+policy]=r
    return result


def descriptors(x,meta):
    vals=np.concatenate([np.nanmedian(x,axis=1),np.nanpercentile(x,75,axis=1)-np.nanpercentile(x,25,axis=1)],axis=1)
    cols=[f'{a}_{stat}' for stat in ('median','iqr') for a in ANGLES]
    return pd.DataFrame(vals,columns=cols).assign(source_id=meta.source_id.to_numpy()).groupby('source_id').mean()


def bootstrap(table,matched=False,seed=42,repeats=2000):
    """Pairwise concordance matrices keep the same participant draws for both scores."""
    rng=np.random.default_rng(seed)
    results=np.zeros(repeats)
    total=0
    observed=0.
    for _,group in table.groupby('outer_fold'):
        parts=[group[group.binary_label.eq(k)].sort_values('pair_id' if matched else 'source_id') for k in (0,1)]
        n,h=map(len,parts)
        if matched and list(parts[0].pair_id)!=list(parts[1].pair_id):
            raise ValueError('Broken demographic pairs')
        delta=np.zeros((h,n))
        for method,sign in [('both_A',1),('visible',-1)]:
            d=parts[1][method].to_numpy()[:,None]-parts[0][method].to_numpy()
            delta+=sign*((d>0)+.5*(d==0))
        ii=rng.integers(n,size=(repeats,n))
        jj=ii if matched else rng.integers(h,size=(repeats,h))
        results+=delta[jj[:,:,None],ii[:,None,:]].sum((1,2))
        total+=h*n
        observed+=delta.sum()
    return dict(difference=observed/total,interval=np.quantile(results/total,[.025,.975]).tolist(),pairs=total,draws=repeats,seed=seed)
