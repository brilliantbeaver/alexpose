"""Write the audit tables that accompany the paper's primary ranking result."""
import hashlib
import pandas as pd
from draft04_publication import BASE, EV, FOCAL, detection_folder, read


def table(headers, rows):
    lines = [headers, ['---'] * len(headers), *rows]
    return '\n'.join('| ' + ' | '.join(map(str, cells)) + ' |' for cells in lines)


def number(value, digits=3):
    return f'{value:.{digits}f}' if pd.notna(value) else 'Unavailable'


def write_companion():
    root = detection_folder()
    folder = root / 'seed_42'
    coverage = {r['endpoint']: r for r in read(folder / 'sequence_coverage.json')['endpoints']}
    observations = []
    for group in ['focal', 'broad', *FOCAL]:
        stages = {v['stage']: v for v in coverage[group]['census']}
        before = stages['observable_or_fallback_before_support']
        common = stages['common_support_combining_confirmed_duplicate_uploads']
        observations.append([group, common['source_sequence_pairs'], common['windows'], common['uploads'],
                             common['recordings'], common['resampling_groups'], before['recordings'] - common['recordings']])
    section = ['# What enters the recording comparison',
               'An annotated sequence can contain several windows, and one recording can contain several sequences. The sequence count is the number of distinct upload and sequence identifiers represented by scheduled windows. Compilations can contain the same walk. A confirmed copy group contributes one recording score. The exclusion column counts losses at the final all-scenario support check, after media, alignment and window screening.',
               table(['Endpoint', 'Sequences', 'Windows', 'Uploads', 'Recording scores', 'Resampling groups', 'Excluded at final check'], observations)]
    support_file = folder / 'sequence_contribution.csv'
    if support_file.is_file():
        finite = pd.read_csv(support_file)
        finite = finite.query("method=='visible' and binary_class=='both' and admission=='common_recordings'")
        section.extend(['## Sequences with measured movement',
                        'A sequence enters these columns when at least one of its windows supplies a finite movement descriptor before imputation. A sequence can contribute to a recording in some scenarios even if it has no measurement in another. These counts describe the observations entering the aggregate. The recording groups remain the units for ranking and uncertainty.',
                        table(['Endpoint','Scheduled sequences','Measurable in any scenario','Measurable in all eight'],
                              [[r.endpoint,r.scheduled_sequences,r.finite_in_any_scenario,r.finite_in_all_eight] for r in finite.itertuples()])])
    section.extend(['## Normal roles within each fold',
                    'The historical assignment was 16 fitting, five reference and seven test normals. Grouping linked demonstrations and requiring usable observations change the numbers with data. Reference recordings are reserved. Only fitting normals estimate the movement distance or train predictors.',
                    table(['Fold', 'Fitting with descriptors', 'Reference with windows', 'Test normals with windows'],
                          [[v['fold'], v['fit_with_descriptor'], v['reference'], v['test_normals']] for v in read(folder / 'fit_status.json')])])
    scores = pd.read_csv(folder / 'recording_scores.csv')
    focal = scores.categories.map(lambda labels: bool(set(labels.split('|')) & set(FOCAL)))
    sub = scores[scores.challenge.eq('leg') & scores.support & (scores.binary_label.eq(0) | focal)]
    section.extend(['## Missing descriptors and repaired positions',
                    'The first percentage measures the share of 16 descriptor dimensions filled by the fitting-normal medians after sequence aggregation. The second measures how many challenged positions contain coordinates after treatment. It counts originally measured positions for clean input. Each mean gives recordings equal weight.',
                    table(['Treatment', 'Recording scores', 'Descriptor imputation', 'Challenged positions with coordinates'],
                          [[m, len(g), f'{100*g.imputed_fraction.mean():.2f}%', f'{100*g.filled_fraction.mean():.1f}%']
                           for m, g in sub.groupby('method') if m != 'view_missingness'])])
    metrics = pd.read_csv(folder / 'all_ranking_metrics.csv')
    same_view = metrics.query("method=='both_A' and challenge=='leg' and endpoint=='focal' and score=='score' and stratum!='all'")
    section.extend(['## View-matched comparisons',
                    'Each row applies the primary ordering rule within one recorded view. The last column uses only folds that contain both classes when some folds have no evaluable pair. The complete four-fold estimate is withheld in those rows.',
                    table(['View', 'Normal', 'Abnormal', 'Supported folds', 'Four-fold repair AUROC', 'Available-fold AUROC'],
                          [[r.stratum.replace('view_', ''), r.normals, r.abnormal, r.supported_folds,
                            number(r.auroc), number(r.available_fold_auroc)] for r in same_view.itertuples()])])
    shifts = pd.read_csv(folder / 'excursion_asymmetry.csv')
    shifts = shifts[shifts.method.eq('both_A')]
    descriptors = ['left_knee_iqr_deg', 'right_knee_iqr_deg', 'left_minus_right_knee_median_deg']
    rows = []
    for name in ['normal', *FOCAL]:
        subset = shifts[shifts.categories.map(lambda categories: name in categories.split('|'))]
        deltas = []
        for descriptor in descriptors:
            g = subset[subset.descriptor.eq(descriptor)].dropna(subset=['mean'])
            n = g['count'].sum()
            deltas.append(number((g['mean'] * g['count']).sum() / n) if n else 'Unavailable')
        rows.append([name, *deltas])
    section.extend(['## Change in knee excursion and asymmetry',
                    'Values are repair minus visible-only in degrees. The first two columns measure change in the interquartile range on the challenged side. The last column measures change in left minus right median knee angle across both sides of the challenge. The means give each recording with a measurable difference equal weight. The full descriptor ledger includes horizontal and vertical ankle excursions in torso lengths.',
                    table(['Folder', 'Left knee range', 'Right knee range', 'Left minus right median'], rows)])
    run = read(folder / 'run.json')
    natural_file = BASE / 'artifacts/draft04/detection' / read(root / 'freeze.json')['identity'] / 'seed_42/natural_gaps.csv'
    if hashlib.sha256(natural_file.read_bytes()).hexdigest() != run['outputs']['natural_gaps.csv']:
        raise ValueError('Natural gap counts differ from the frozen detector')
    gaps = pd.read_csv(natural_file)
    keys = ['source_id', 'side', 'samples', 'missing_joint_bits']
    assert gaps.groupby(keys).runs.nunique().max() == 1
    gaps = gaps.drop_duplicates(keys)
    names = ['knee','ankle','heel','forefoot']
    gaps['footprint'] = gaps.missing_joint_bits.map(lambda mask: ' + '.join(j for i,j in enumerate(names) if mask & (1 << i)))
    distribution = gaps.groupby(['side','footprint','samples'], as_index=False).runs.sum()
    distribution.to_csv(EV / 'natural_gap_distribution.csv', index=False)
    natural_counts = []
    for side, group in gaps.groupby('side'):
        runs = int(group.runs.sum())
        count = lambda condition: int(group.loc[condition, 'runs'].sum())
        natural_counts.append([side,runs,count(group.samples.lt(8)),count(group.samples.eq(8)),count(group.samples.gt(8)),
                               count(group.missing_joint_bits.eq(15)),count(group.missing_joint_bits.eq(15)&group.samples.eq(8))])
    section.extend(['## How often the simulated gap occurred naturally',
                    'Each challenge hides all four joints on one side for eight samples. In the clean fitting-normal inputs, we counted consecutive samples with the same set of missing joint coordinates within a window. A missing pelvis can make multiple normalized coordinates unavailable. A run can end at a window boundary. These counts describe observability and give no measured position for a naturally absent landmark.',
                    table(['Side','Natural runs','1–7 samples','8 samples','9–32 samples','All four absent','All four for 8 samples'], natural_counts),
                    'Each fitting recording contributes once across the four folds. [Natural counts by side, footprint and duration](natural_gap_distribution.csv)'])
    influence = pd.read_csv(folder / 'influence.csv')
    baseline = influence.delta_full.iloc[0]
    most = influence.iloc[(influence.delta_without - baseline).abs().argmax()]
    if root.name=='full':
        strict = read(folder/'clock_disjoint/summary.json')['results']
        pooling = read(folder/'sequence_pooling/summary.json')['results']
        paired = pd.read_csv(folder/'paired_intervals.csv')
        treatments = []
        for ep in ['focal','broad']:
            v = paired[(paired.endpoint==ep)&(paired.comparator=='visible')&(paired.metric=='score')&
                       (paired.challenge=='leg')&(paired.stratum=='all')].iloc[0]
            methods = [('Primary',v),('One upload per copy',coverage[ep]['canonical_paired_ranking'])]
            pooled = next(r for r in pooling if r['endpoint']==ep)
            methods.append(('Pool sequence descriptors before scoring',next(c for c in pooled['paired'] if c['comparator']=='visible')))
            for mode,title in [('combined_copy_uploads','Disjoint intervals across annotations'),('canonical_upload','Disjoint intervals and one upload per copy')]:
                row = next(r for r in strict if r['endpoint']==ep and r['copy_handling']==mode)
                methods.append((title,next(c for c in row['intervals'] if c['comparator']=='visible')))
            for title,v in methods:
                treatments.append([ep,title,number(v['difference']),number(v['lower']),number(v['upper'])])
        section.extend(['## Copy handling and disjoint time intervals',
                        'Each difference is the AUROC of anatomical both-leg repair minus visible-only AUROC. Intervals resample recording groups with both methods paired. The first three schedules space windows within each annotation. The last two prevent time overlap even between different annotations from one upload.',
                        table(['Endpoint','Schedule and copy handling','Difference','95% lower','95% upper'],treatments)])
    section.extend(['## Influence of individual recording groups',
                    f'The paired AUROC difference was {baseline:.3f}. Omitting one group at a time gave differences from {influence.delta_without.min():.3f} to {influence.delta_without.max():.3f}. The largest change followed omission of `{most.cluster_id}`, which gave {most.delta_without:.3f}. This sensitivity retains the fitted predictors.',
                    f'All tables above use the primary training draw. [Sequence counts]({folder.relative_to(EV)}/sequence_coverage.json) · [Coverage by condition, view and assistance]({folder.relative_to(EV)}/coverage.csv) · [Fold and view results]({folder.relative_to(EV)}/all_ranking_metrics.csv) · [Descriptor changes]({folder.relative_to(EV)}/excursion_asymmetry.csv) · [Influence]({folder.relative_to(EV)}/influence.csv)'])
    (EV / 'recording_summary.md').write_text('\n\n'.join(section) + '\n')
