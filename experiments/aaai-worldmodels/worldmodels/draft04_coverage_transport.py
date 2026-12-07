"""Measure normal-only posture forecasts across the retained GAVD contexts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import LABELS, sha256_file
from .draft04_coverage import OUTPUT
from .settings import PROJECT
from .v2_models import ForecastConfig, TARGET_JOINTS, causal_features, fit_forecaster, predict_forecaster

SCORES = ['persistence', 'posture']


def leg_mse(prediction, target, valid):
    """Average over observed coordinates within leg, then give each leg equal mass."""
    errors = ((prediction-target)**2).mean(axis=-1)
    per_leg = []
    for side in (slice(0,4), slice(4,8)):
        keep = valid[:,:,side]
        denominator = keep.sum((1,2))
        if not denominator.all():
            raise ValueError('Insufficient bilateral support')
        per_leg.append(np.where(keep, errors[:,:,side], 0).sum((1,2))/denominator)
    return np.mean(per_leg, axis=0)


def grouped_errors(rows):
    sequence = rows.groupby(['group_id','source_id','sequence_id'])[SCORES].mean()
    return sequence.groupby(['group_id','source_id']).mean().groupby('group_id').mean()


def summarize(panel, rows):
    groups = grouped_errors(rows)
    base, model = groups.mean()
    differences = (groups.persistence-groups.posture).to_numpy()
    rng = np.random.default_rng(271105)
    # Tiny panels are reported descriptively and receive no uncertainty interval.
    low, high = (None, None)
    if len(groups) >= 5:
        draws = rng.choice(differences, size=(10000,len(groups))).mean(1)
        low, high = np.quantile(draws,[.025,.975]).tolist()
    return dict(panel=panel, windows=len(rows), sequences=rows.sequence_id.nunique(), uploads=rows.source_id.nunique(),
                groups=len(groups), persistence_mse=base, posture_mse=model, difference=base-model,
                relative_reduction=1-model/base, ci_low=low, ci_high=high,
                groups_improved=int((differences>0).sum()))


def run(output=OUTPUT):
    output = Path(output)
    receipt = json.loads((output/'cohort_identity.json').read_text())
    for name in ('windows.csv','windows.npz','sequences.csv'):
        if sha256_file(output/name) != receipt['outputs'][name]:
            raise ValueError('Cohort identity changed')
    meta = pd.read_csv(output/'windows.csv')
    with np.load(output/'windows.npz') as archive:
        x, v, t = (archive[k] for k in ('x','valid','times'))
    if len(meta)!=len(t) or meta.groupby('group_id').fold.nunique().max()!=1:
        raise ValueError('Nonisolated folds or misaligned windows')
    historical_path = PROJECT/'docs/draft03/sequence_level_forecast_errors.csv'
    historical = pd.read_csv(historical_path)
    catalog = pd.read_csv(output/'sequences.csv')
    contract = ['source_id','group_id','label']
    if catalog.groupby('source_id').group_id.nunique().max() != 1:
        raise ValueError('Catalog source assigned to multiple recording groups')
    expected = meta[['sequence_id']].merge(catalog[['sequence_id',*contract]], on='sequence_id', validate='many_to_one', how='left')
    if not expected[contract].equals(meta[contract]):
        raise ValueError('Window sequence, label, upload or related group disagrees with catalog')
    historical_groups = set(catalog.loc[catalog.source_id.isin(historical.source_id), 'group_id'])
    meta['prior_sequence'] = meta.sequence_id.isin(historical.sequence_id)
    meta['prior_upload'] = meta.source_id.isin(historical.source_id)
    meta['prior_group'] = meta.group_id.isin(historical_groups)
    assert (meta.loc[meta.prior_sequence,'prior_upload']).all()
    meta['persistence'] = np.nan
    meta['posture'] = np.nan
    fits = []
    for fold in sorted(meta.fold.unique()):
        train = (meta.fold!=fold) & meta.label.eq('normal')
        test = meta.fold==fold
        if set(meta.loc[train,'group_id']) & set(meta.loc[test,'group_id']):
            raise ValueError('Leaking group across training and evaluation')
        fit = fit_forecaster(x[train,:16],v[train,:16],t[train,:16],x[train,16:],v[train,16:],
                             meta.loc[train].reset_index(drop=True),ForecastConfig(mode='ridge_posture',ridge_alpha=10.))
        pred = predict_forecaster(fit,x[test,:16],v[test,:16],t[test,:16])
        _, anchors, known = causal_features(x[test,:16],v[test,:16],t[test,:16],mode='ridge_posture')
        support = v[test,16:][:,:,TARGET_JOINTS] & known[:,None]
        truth = x[test,16:][:,:,TARGET_JOINTS]
        meta.loc[test,'persistence'] = leg_mse(anchors[:,None], truth, support)
        meta.loc[test,'posture'] = leg_mse(pred, truth, support)
        fits.append(dict(fold=int(fold), training_groups=fit['training_group_ids'], training_windows=int(train.sum()),
                         training_identity=fit['training_input_sha256'], testing_groups=sorted(meta.loc[test,'group_id'].unique())))
    if not np.isfinite(meta[SCORES]).all().all():
        raise ValueError('Incomplete forecast panel')
    panels = [('all',meta),('normal',meta[meta.label=='normal']),
              ('four focal conditions',meta[meta.label.isin(set(LABELS)-{'normal'})]),
              ('seven other contexts',meta[~meta.focal]),('groups absent from draft03',meta[~meta.prior_group])]
    panels += [('label: '+label, rows) for label, rows in meta.groupby('label')]
    results = pd.DataFrame([summarize(name, rows) for name, rows in panels])
    results.to_csv(output/'transport.csv', index=False)
    strata = [(f'{column}: {value}', rows) for column in ['view','assistance'] for value, rows in meta.groupby(column)]
    pd.DataFrame([summarize(name, rows) for name, rows in strata]).to_csv(output/'recording_context.csv', index=False)
    meta[['window_id','sequence_id','source_id','group_id','label','fold','prior_sequence','prior_upload','prior_group',*SCORES]].to_csv(
        output/'transport_windows.csv',index=False)
    overlap = dict(previous_sequences=historical.sequence_id.nunique(), previous_uploads=historical.source_id.nunique(),
                   shared_sequences=meta.loc[meta.prior_sequence,'sequence_id'].nunique(),
                   shared_uploads=meta.loc[meta.prior_upload,'source_id'].nunique(),
                   shared_groups=meta.loc[meta.prior_group,'group_id'].nunique(),
                   new_groups=meta.loc[~meta.prior_group,'group_id'].nunique())
    manifest = dict(identity='draft04-gavd-posture-transport-v1', cohort=receipt['identity'], cohort_sha256=sha256_file(output/'cohort_identity.json'),
                    fits=fits, overlap=overlap, historical_membership_sha256=sha256_file(historical_path),
                    bootstrap='10000 paired group draws, seed 271105, fixed fitted predictions, descriptive percentile intervals for >=5 groups',
                    source_code_sha256=sha256_file(__file__), forecaster_code_sha256=sha256_file(PROJECT/'worldmodels/v2_models.py'),
                    outputs={name:sha256_file(output/name) for name in ['transport.csv','transport_windows.csv','recording_context.csv']})
    (output/'transport_identity.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return results
