"""Notebook 21 follows a recorded ankle through the missing-leg detector."""
import nbformat as nb


def cells():
    m, c = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    return [
        m("""# 21. Does repairing a leg gap change the ranking of a recording?

An ankle can disappear behind the other leg while a person is walking. Here we hide it deliberately, along with the knee, heel and forefoot on the same side. We can then compare what remains visible with what a normal-only model restores. The answer for a single ankle is measured in torso lengths. The answer for a whole recording is a rank among other recordings.

The code reads reviewed sequence records, the frozen fold assignments and the fitted results from this edition. Run the cohort, prediction and detection producers in the [protocol](../protocol.md) first. This notebook uses one real window for its trace and the full set of supported recordings in the numerical summary."""),
        c("""from pathlib import Path
import json
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

locations = [Path.cwd(), *Path.cwd().parents, Path.cwd() / 'experiments/aaai-astad']
exp = next(p for p in locations if (p / 'aaai_gait/iteration_scoring.py').is_file())
sys.path.insert(0, str(exp))
from aaai_gait.data import JOINTS, file_sha256
from aaai_gait.draft04_detector import repair_batch, endpoint_metrics
from aaai_gait.draft04_detector_windows import materialize, footprint
from aaai_gait.iteration_scoring import local_movement_features

det = exp / 'docs/draft04/evidence/detection'
if (det / 'full/seed_42/run.json').is_file():
    public, observed_file, schedule = det / 'full', 'full_accepted_sequences.csv', 'all reviewed intervals'
else:
    public, observed_file, schedule = det, 'accepted_sequences.csv', 'one reviewed interval per recording'
freeze = json.loads((public / 'freeze.json').read_text())
run = exp / 'artifacts/draft04/detection' / freeze['identity'] / 'seed_42'
accepted_path = exp / 'docs/draft04/evidence/cohort' / observed_file
assert file_sha256(accepted_path) == freeze['accepted_rows_sha256']
windows, meta = materialize(accepted_path, exp)
roles = pd.read_csv(exp / freeze['config'].get('role_table','docs/draft04/evidence/detection/reviewed_catalog_roles.csv'))
print(f"Loaded {len(windows)} nonoverlapping windows from {meta.source_id.nunique()} reviewed uploads.")
print(f"Frozen detection run {freeze['identity']}, using {schedule}.")"""),
        m("""## Follow the same ankle through one window

We choose the first source and window in lexical order with a visible left ankle in the interior eight-sample gap. This example selection makes the trace readable and has no effect on the ranking analysis. Each raw landmark must lie inside the decoded image and reach 0.5 confidence. The mask is applied before calculating the body reference and constructing predictors. All four challenged joints disappear together. A natural gap elsewhere remains missing."""),
        c("""ankle = JOINTS.index(27)
side, offset = 'left', 8
i = next(i for i,w in enumerate(windows) if np.isfinite(w.coordinates()[8:16,ankle,0]).any())
w, row = windows[i], meta.iloc[i]
clean = w.coordinates()
visible = w.coordinates(side, offset)
q = footprint(side, offset)
fold = int(roles.set_index('source_id').loc[row.source_id, 'outer_fold'])
record = json.loads((run / 'run.json').read_text())
checkpoint = f'seed_42_fold_{fold}.joblib'
candidates = list((exp / 'artifacts/draft04/prediction').glob('*/'+checkpoint))
matches = [p for p in candidates if file_sha256(p) == record['model_sha256'].get(checkpoint)]
bundles = joblib.load(matches[0]) if matches else None
methods = repair_batch(visible[None], q, bundles)
assert np.isnan(visible[q]).all()
print(row[['source_id','sequence_id','view','start_seconds']].to_string())
print('Available repairs:', ', '.join(methods))
times = np.arange(32) / 15
fig, ax = plt.subplots(figsize=(8,3.4), layout='constrained')
ax.axvspan(8/15, 16/15, alpha=.12, color='grey', label='Artificial gap')
ax.plot(times,clean[:,ankle,0], color='black', ls=':', marker='.', label='Original measurement')
ax.plot(times,visible[:,ankle,0], color='#137d76', lw=2.5,label='Visible input')
for name, color in [('interpolation','#ad6022'),('both_A','#613e89')]:
    if name in methods:
        part = methods[name][0, 8:16, ankle, 0]
        ax.plot(times[8:16],part,marker='o',ms=3,color=color,label=name.replace('both_A','Both-leg repair'))
ax.set(xlabel='Time since window start (seconds)',ylabel='Ankle x relative to pelvis (torso lengths)')
ax.legend(fontsize=8, ncol=2)
plt.show()"""),
        m("""The dotted trace shows the coordinate saved for error measurement. It never enters a repair. The colored trace in the shaded block shows what the method could fill. An internal gap can have endpoints on both sides. At the beginning or end of a window, interpolation has only one endpoint and therefore leaves the gap open."""),
        c("""from dataclasses import replace
raw_xy, conf = w.xy.copy(), w.confidence.copy()
raw_index = (w.times - w.start_seconds) * 15
hidden_raw = np.ix_((raw_index >= offset-1e-7) & (raw_index < offset+8-1e-7), q.any(0))
raw_xy[hidden_raw] = [-3000., 1e6]
conf[hidden_raw] = np.nan
perturbed = replace(w, xy=raw_xy, confidence=conf).coordinates(side,offset)
np.testing.assert_equal(visible,perturbed)
after = repair_batch(perturbed[None],q,bundles)
for k in after:
    np.testing.assert_equal(after[k],methods[k])
print('Perturbing raw hidden coordinates and confidence left all visible features and repairs unchanged.')
edge = footprint('left',0)
v_edge = w.coordinates('left',0)
interp = repair_batch(v_edge[None], edge, {})['interpolation'][0]
print('Observable interpolation points at a left-edge gap:', np.isfinite(interp[edge]).all(1).sum(), 'of', int(edge.sum()))"""),
        m("""## Follow the recording into the ranking

Each window produces 16 descriptors of movement. An ankle excursion is the middle 50% range of positions. A knee angle is measured in projected image coordinates. For each scenario the analysis averages windows within a sequence and then averages sequences within a recording. Only then does it measure distance from fitting-normal recordings. Each recording receives one mean of eight scenario distances. A paired comparison requires some visible knee or ankle information on the challenged side in all eight scenarios."""),
        c("""items = []
for name, val in {'clean':clean[None], **methods}.items():
    array, labels = local_movement_features(val,15.)
    items.append(pd.Series(array[0],index=labels,name=name))
table = pd.concat(items,axis=1)
display(table.loc[['left_ankle_x_iqr_torso','left_knee_median_deg','left_minus_right_knee_median_deg']].round(4))
sc = pd.read_csv(run/'scenario_scores.csv')
mine = sc[(sc.source_id==row.source_id)&(sc.challenge=='leg')]
display(mine.pivot(index=['side','start'],columns='method',values='score').round(3))
recordings = pd.read_csv(public/'seed_42/recording_scores.csv')
ranked = recordings[recordings.challenge=='leg'].copy()
ranked['rank_within_fold'] = ranked.groupby(['outer_fold','method']).score.rank(ascending=False,method='average')
rec_id = roles.set_index('source_id').loc[row.source_id,'recording_id']
display(ranked[ranked.recording_id.eq(rec_id)][['method','score','rank_within_fold','support','imputed_fraction']].round(4))"""),
        m("""## Compare the groups

The area under the receiver operating characteristic curve (AUROC) estimates how often a recording in an abnormal folder scores above a normal recording from the same fold. A tie contributes half. We weight fold estimates by the number of normal–abnormal pairs. Average precision measures how often a recording near the top of the ranking belongs to the target group. Its baseline depends on that group's prevalence. The four conditions share the same normal reference population."""),
        c("""reports = json.loads((public/'seed_42/metrics.json').read_text())
summary = []
for result in reports:
    scores = result.get('metrics',{})
    summary.append(dict(endpoint=result['endpoint'],normal=result['normals'],abnormal=result['abnormal'],
                        folds=result['supported_folds'],prevalence=result.get('prevalence',np.nan),
                        visible_AUROC=scores.get('visible',{}).get('auroc',np.nan),
                        repair_AUROC=scores.get('both_A',{}).get('auroc',np.nan),
                        repair_AP=scores.get('both_A',{}).get('average_precision',np.nan)))
display(pd.DataFrame(summary).round(3))
census = json.loads((public/'seed_42/sequence_coverage.json').read_text())
focal = next(r for r in census['endpoints'] if r['endpoint']=='focal')
display(pd.DataFrame(focal['census']))
print('One upload per confirmed copy group:', focal['canonical_paired_ranking'])
contribution_file = public/'seed_42/sequence_contribution.csv'
if contribution_file.is_file():
    contribution = pd.read_csv(contribution_file)
    display(contribution.query("endpoint == 'focal' and admission == 'common_recordings' and binary_class == 'both'")[
        ['method','scheduled_sequences','finite_in_any_scenario','finite_in_all_eight','challenged_side_all_eight']])
strict_path=public/'seed_42/clock_disjoint/summary.json'
if strict_path.is_file():
    strict_rows=[]
    for r in json.loads(strict_path.read_text())['results']:
        if r['endpoint']=='focal':
            delta=next(row for row in r['intervals'] if row['comparator']=='visible')
            strict_rows.append({'copy handling':r['copy_handling'],'normal recordings':r['normals'],
                                'abnormal recordings':r['abnormal'],'AUROC change':delta['difference'],
                                'interval low':delta['lower'],'interval high':delta['upper']})
    print('When windows sharing upload time are removed')
    display(pd.DataFrame(strict_rows).round(3))
out, intervals = endpoint_metrics(ranked,'focal',repeats=2000,seed=4204)
if intervals:
    display(pd.DataFrame(intervals)[['comparator','difference','lower','upper']].round(4))
else:
    print('The paired focal interval lacks four complete fitted folds with both classes.')
coverage = pd.read_csv(public/'seed_42/coverage.csv')
display(coverage[coverage.method.eq('visible')].groupby('categories').agg(
    recording_view_entries=('recordings','sum'), supported_entries=('supported','sum'),
    mean_stratum_imputation=('mean_imputed_fraction','mean')).round(3))"""),
        m("""The three coverage rows show what entered scoring, what passed all eight support checks and what remains when a copied recording contributes a single upload. The main comparison averages the two scores for confirmed copies. Intervals resample entire recording groups within each fold and class. They condition on the fitted models. The input schedule printed above determines which reviewed intervals contribute to each recording. A change in prediction error on normal targets and a change in the rank of abnormal recordings remain separate outcomes."""),
    ]
