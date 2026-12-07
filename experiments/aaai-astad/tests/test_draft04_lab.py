import numpy as np
import pandas as pd
from aaai_gait.draft04_lab import bootstrap, challenge, repairs, training_masks


def test_hidden_values_and_missing_target_do_not_change_features():
    rng=np.random.default_rng(13)
    x=rng.normal(size=(3,32,6)).astype('f')
    for side in (0,1):
        joints=[2+side,4+side]
        for t in (0,8,16,24):
            perturbed=x.copy()
            perturbed[:,t:t+8,joints]=np.nan
            a,wi,q,f=challenge(x,side,t)
            b,wj,r,g=challenge(perturbed,side,t)
            np.testing.assert_array_equal(a,b)
            assert np.isnan(a[:,t:t+8,joints]).all()
            np.testing.assert_array_equal(wi,wj)
            np.testing.assert_array_equal(q,r)
            for k in f:
                np.testing.assert_array_equal(f[k],g[k])
    x[:,12,1]=np.nan
    v=repairs(x,0,0,{})
    assert np.isnan(v['interpolation'][:,:8,[2,4]]).all()
    assert np.isnan(v['interpolation'][:,12,1]).all()


def test_lab_mask_budget_and_exchange():
    a=training_masks(33,440,False).reshape(-1,8,6)
    b=training_masks(33,440,True).reshape(-1,8,6)
    assert (a.sum((1,2))==24).all()
    np.testing.assert_array_equal(a.sum(2),b.sum(2))
    np.testing.assert_array_equal(a[:,:,[0,1,2,3,5,4]],b)


def test_fold_pair_weighting_and_matched_interval():
    rows=[]
    for fold,n in enumerate([3,4,5,6]):
        for i in range(n):
            for y in (0,1):
                rows.append(dict(outer_fold=fold,source_id=f'{fold}/{i}/{y}',binary_label=y,
                                 visible=0.,both_A=y if fold<3 else 1-y,pair_id=f'{fold}/{i}'))
    d=pd.DataFrame(rows)
    expected=.5*(9+16+25-36)/(9+16+25+36)
    for matched in (False,True):
        result=bootstrap(d,matched,repeats=20)
        np.testing.assert_allclose([result['difference'],*result['interval']],expected)
