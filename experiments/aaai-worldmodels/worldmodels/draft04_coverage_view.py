"""Post hoc equal-view transport sensitivity for the fixed forecast table."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .data import LABELS, sha256_file
from .draft04_coverage import OUTPUT
from .draft04_coverage_transport import grouped_errors

VIEWS = ('front','back','left side','right side')
PROTOCOL_SHA = '14f7e9796f6669d7f1f11e57f3b9cde3d46dddf8ebf97faef1fc1084e7d4479e'


def estimate(output=OUTPUT):
    if sha256_file(output/'view_standardization_protocol.json') != PROTOCOL_SHA:
        raise ValueError('View standardization protocol has changed')
    receipt = json.loads((output/'transport_identity.json').read_text())
    if sha256_file(output/'transport_windows.csv') != receipt['outputs']['transport_windows.csv']:
        raise ValueError('Underlying forecasts have changed')
    cohort = json.loads((output/'cohort_identity.json').read_text())
    if sha256_file(output/'windows.csv') != cohort['outputs']['windows.csv']:
        raise ValueError('Underlying view annotations have changed')
    forecast = pd.read_csv(output/'transport_windows.csv')
    views = pd.read_csv(output/'windows.csv', usecols=['window_id','view'])
    meta = forecast.merge(views,on='window_id',validate='one_to_one')
    if len(meta) != len(forecast) or len(meta) != len(views):
        raise ValueError('Incomplete intersection of windows and forecast rows')
    analyses = [('normal',meta[meta.label=='normal']),
                ('four focal non-normal folders',meta[meta.label.isin(set(LABELS)-{'normal'})]),
                ('seven other contexts',meta[~meta.label.isin(LABELS)])]
    details, pooled = [], []
    for panel, full in analyses:
        rows = full[full.view.isin(VIEWS)]
        by_view = {}
        for view in VIEWS:
            data = rows.loc[rows.view==view]
            errors = grouped_errors(data)
            by_view[view] = errors.persistence - errors.posture
            details.append(dict(panel=panel,view=view,groups=len(errors),uploads=data.source_id.nunique(),
                                sequences=data.sequence_id.nunique(),windows=len(data),gain=by_view[view].mean()))
        table = pd.DataFrame(by_view)
        if table.notna().sum().min() == 0:
            raise ValueError(f'At least one view lacks group support in {panel}')
        rng = np.random.default_rng(271106)
        counts = rng.multinomial(len(table),np.repeat(1/len(table),len(table)),size=10000)
        den = counts @ table.notna().astype(float).to_numpy()
        num = counts @ table.fillna(0).to_numpy()
        usable = den.min(axis=1)>0
        mean_draws = (num[usable] / den[usable]).mean(axis=1)
        low,high = np.quantile(mean_draws,[.025,.975])
        restricted = grouped_errors(rows)
        pooled.append(dict(panel=panel,eligible_windows=len(rows),excluded_windows=len(full)-len(rows),
                           eligible_groups=len(table),restricted_group_gain=(restricted.persistence-restricted.posture).mean(),
                           equal_view_gain=table.mean(axis=0).mean(),ci_low=low,ci_high=high,
                           discarded_bootstrap_replicates=(~usable).sum()))
    table, summary = pd.DataFrame(details), pd.DataFrame(pooled)
    table.to_csv(output/'view_cells.csv',index=False)
    summary.to_csv(output/'view_standardized.csv',index=False)
    return table, summary


if __name__ == '__main__':
    for result in estimate():
        print(result.to_string(index=False))
