"""Conservative sensitivity excluding native-time overlap with any other folder label."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import LABELS, sha256_file
from .draft04_coverage import OUTPUT
from .draft04_coverage_transport import summarize
from .draft04_direction import run as direction_run
from .draft04_adaptive import group_means
from .settings import PROJECT, REPOSITORY


def checked(path, expected):
    if sha256_file(path) != expected:
        raise ValueError(f'Input hash mismatch: {path.name}')


def overlaps(windows, catalog):
    columns = ['source_id','sequence_id','group_id','label','first_frame','last_frame']
    normal = windows[['window_id',*columns]].merge(catalog[columns],on='source_id',suffixes=('','_other'))
    mixed = normal[(normal.label != normal.label_other) & (normal.first_frame <= normal.last_frame_other)
                   & (normal.last_frame >= normal.first_frame_other)].copy()
    mixed['intersection_first_frame'] = mixed[['first_frame','first_frame_other']].max(axis=1)
    mixed['intersection_last_frame'] = mixed[['last_frame','last_frame_other']].min(axis=1)
    return mixed.sort_values(['source_id','first_frame','sequence_id_other'])


def run(output=OUTPUT):
    output = Path(output)
    cohort = json.loads((output/'cohort_identity.json').read_text())
    for name in ['sequences.csv','windows.csv','windows.npz']:
        checked(output/name,cohort['outputs'][name])
    meta = pd.read_csv(output/'windows.csv')
    catalog = pd.read_csv(output/'sequences.csv')
    if catalog.groupby('source_id').group_id.nunique().max()!=1:
        raise ValueError('Inconsistent source grouping in annotation catalog')
    contract = ['source_id','sequence_id','label','group_id']
    if len(meta.merge(catalog[contract],on=contract,validate='many_to_one'))!=len(meta):
        raise ValueError('Inconsistent window metadata vs catalog')
    # Recheck native ranges against every raw annotation, including unscored sequences.
    for row in catalog.itertuples():
        path = REPOSITORY / row.csv_path
        checked(path,row.csv_sha256)
        frames = pd.read_csv(path,usecols=['frame_num']).frame_num
        if (frames.min(),frames.max()) != (row.first_frame,row.last_frame):
            raise ValueError('Incorrect interval endpoint')
    evidence = overlaps(meta,catalog)
    evidence.to_csv(output/'cross_label_intersections.csv',index=False)
    use = ~meta.window_id.isin(evidence.window_id)
    clean = meta.loc[use]
    if set(evidence.label).union(evidence.label_other) & {'normal'}:
        raise ValueError('Normal training observations affected; frozen predictions cannot be reused')
    transport = json.loads((output/'transport_identity.json').read_text())
    checked(output/'transport_windows.csv',transport['outputs']['transport_windows.csv'])
    predictions = pd.read_csv(output/'transport_windows.csv')
    if len(predictions.merge(meta[['window_id',*contract]],on=['window_id',*contract],validate='one_to_one'))!=len(meta):
        raise ValueError('Transport predictions disagree with cohort')
    scores = predictions[~predictions.window_id.isin(evidence.window_id)]
    context_rows = []
    for name, table in [('original panel',predictions),('cross-label windows excluded',scores)]:
        additional = table[~table.label.isin(LABELS)]
        for panel, subset in [('seven other contexts',additional),
                              ('six other contexts excluding exercise',additional[additional.label!='exercise']),
                              ('exercise alone',additional[additional.label=='exercise'])]:
            context_rows.append(dict(analysis=name, **summarize(panel, subset)))
    pd.DataFrame(context_rows).to_csv(output/'exercise_transport_sensitivity.csv',index=False)
    panels = [('all',scores),('normal',scores[scores.label=='normal']),
              ('four focal conditions',scores[scores.label.isin(set(LABELS)-{'normal'})]),
              ('seven other contexts',scores[~scores.label.isin(LABELS)]),
              ('groups absent from draft03',scores[~scores.prior_group]),
              *[(f'label: {k}',v) for k,v in scores.groupby('label')]]
    pd.DataFrame([summarize(name,rows) for name,rows in panels]).to_csv(output/'cross_label_transport.csv',index=False)
    adaptive_dir = PROJECT/'artifacts/draft04_adaptive'
    path = adaptive_dir/'adaptive_windows.csv'
    adaptive_receipt = json.loads((adaptive_dir/'adaptive_manifest.json').read_text())
    checked(path,adaptive_receipt['hashes'][str(path.relative_to(PROJECT))])
    mix = pd.read_csv(path)
    if len(mix.merge(meta[['window_id',*contract]],on=['window_id',*contract],validate='one_to_one'))!=len(mix):
        raise ValueError('Mixture predictions disagree with cohort')
    mix = mix[~mix.window_id.isin(evidence.window_id)]
    results = []
    for name, rows in [('seven other contexts',mix[~mix.label.isin(LABELS)]),
                       ('four focal conditions',mix[mix.label.isin(set(LABELS)-{'normal'})]),
                       ('normal',mix[mix.label=='normal']),('all',mix)]:
        groups = group_means(rows)
        draws = np.random.default_rng(271129).integers(len(groups),size=(10000,len(groups)))
        for reference,method in [('persistence','half'),('posture','half'),('half','adaptive')]:
            gain = (groups[reference]-groups[method]).to_numpy()
            low, high = np.quantile(gain[draws].mean(axis=1),[.025,.975])
            results.append(dict(panel=name,reference=reference,method=method,windows=len(rows),groups=len(groups),
                                gain=gain.mean(),lower95=low,upper95=high,wins=(gain>0).sum()))
    pd.DataFrame(results).to_csv(output/'cross_label_mixture.csv',index=False)
    with np.load(output/'windows.npz') as arrays, threadpool_limits(limits=1):
        _,direction,_ = direction_run(arrays['x'][use],arrays['valid'][use],arrays['times'][use],clean.reset_index(drop=True))
    direction.to_csv(output/'cross_label_direction.csv',index=False)
    names = ['cross_label_intersections.csv','cross_label_transport.csv','cross_label_mixture.csv','cross_label_direction.csv','exercise_transport_sensitivity.csv']
    record = dict(identity='draft04-cross-label-overlap-sensitivity-v1',inclusive_native_ranges=True,
                  original_windows=len(meta),retained_windows=len(clean),excluded_windows=int((~use).sum()),
                  excluded_sources=evidence.source_id.unique().tolist(),normal_windows_excluded=0,
                  source_code_sha256=sha256_file(__file__),
                  inputs={str(p.relative_to(PROJECT)):sha256_file(p) for p in [output/'cohort_identity.json',output/'transport_identity.json',
                         adaptive_dir/'adaptive_manifest.json',PROJECT/'worldmodels/draft04_direction.py']},
                  outputs={n:sha256_file(output/n) for n in names})
    (output/'cross_label_identity.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__ == '__main__':
    run()
