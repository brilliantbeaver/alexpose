"""Rebuild a source-time-disjoint GAVD panel from the reviewed native pose release."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import LABELS, sha256_file
from .restart_data import CONTEXT, FRAMES, STRIDE, supported_window, window_identity
from .settings import PROJECT, REPOSITORY
from .v2_data import all_annotations, common_support

ASTAD = REPOSITORY / 'experiments/aaai-astad'
EVIDENCE = ASTAD / 'docs/draft04/evidence/cohort'
OUTPUT = PROJECT / 'artifacts/draft04_coverage'
MODEL_HASH = '4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad'


def source_groups(uploads, series):
    """Union repeated footage and visually related presentation series transitively."""
    parent = {s: s for s in uploads.source_id}

    def root(s):
        while parent[s] != s:
            s = parent[s]
        return s

    for table, column in [(uploads, 'recording_id'), (uploads, 'current_video_sha256'), (series, 'series')]:
        for _, rows in table.loc[table[column].fillna('').ne('')].groupby(column):
            ids = sorted({root(i) for i in rows.source_id})
            for i in ids[1:]:
                parent[i] = ids[0]
    return {s: root(s) for s in parent}


def grid_spans(frames, times):
    """Choose nearest measured presentations on a 10 Hz grid within uninterrupted spans."""
    gap = (np.diff(frames) != 1) | (np.diff(times) > .15)
    for idx in np.split(np.arange(len(frames)), np.flatnonzero(gap) + 1):
        clock = times[idx]
        grid = clock[0] + np.arange(int(np.floor((clock[-1] - clock[0]) * 10 + 1e-8)) + 1) / 10
        right = np.minimum(clock.searchsorted(grid), len(clock) - 1)
        left = np.maximum(right - 1, 0)
        nearest = np.where(abs(clock[left] - grid) <= abs(clock[right] - grid), left, right)
        yield idx[nearest], grid


def verified_load(row):
    pose_path, clock_path = ASTAD / row.pose_path, ASTAD / row.clock_path
    if sha256_file(pose_path) != row.pose_sha256 or sha256_file(clock_path) != row.clock_sha256:
        raise ValueError(f'Changed pose or clock for {row.sequence_id}')
    times = np.load(clock_path, allow_pickle=False)
    with np.load(pose_path, allow_pickle=False) as pose:
        provenance = json.loads(str(pose['provenance']))
        expected = dict(sequence_id=row.sequence_id, source_id=row.source_id, csv_sha256=row.csv_sha256,
                        video_sha256=row.video_sha256, model_sha256=MODEL_HASH, frame_number_base=1,
                        bbox_margin=.05, min_visibility=.5, version='aaai_bbox_xy_v1')
        if provenance != expected:
            raise ValueError(f'Changed pose provenance for {row.sequence_id}')
        frames = pose['frame_numbers']
        if (times.shape != frames.shape or not np.isfinite(times).all() or
                np.any(np.diff(times) <= 0) or np.any(np.diff(frames) <= 0) or not pose['decoded'].all()):
            raise ValueError(f'Invalid native clock or frame support for {row.sequence_id}')
        return pose['raw_xy'], pose['confidence'], frames, times


def assign_folds(meta):
    """Balance normal-bearing series across five folds without consulting coordinates."""
    groups = meta.groupby('group_id').label.agg(lambda s: 'normal' in set(s))
    rng = np.random.default_rng(271104)
    folds = {}
    for normal in (True, False):
        ids = groups.index[groups == normal].to_numpy().copy()
        rng.shuffle(ids)
        folds.update({group: i % 5 for i, group in enumerate(ids)})
    return meta.group_id.map(folds)


def prepare(output=OUTPUT):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    receipt = json.loads((EVIDENCE / 'full_receipt.json').read_text())
    inputs = ['full_accepted_sequences.csv', 'full_attrition.csv', 'full_uploads.csv', 'full_related_recordings.csv']
    for name in inputs:
        if sha256_file(EVIDENCE / name) != receipt['evidence_sha256'][name]:
            raise ValueError(f'Upstream review evidence changed: {name}')
    catalog = all_annotations(REPOSITORY)
    previous = pd.read_csv(EVIDENCE / inputs[1])
    accepted = pd.read_csv(EVIDENCE / inputs[0], keep_default_na=False)
    uploads = pd.read_csv(EVIDENCE / inputs[2])
    relations = pd.read_csv(EVIDENCE / inputs[3])
    groups = source_groups(uploads, relations)
    catalog = catalog.merge(previous[['source_id', 'sequence_id', 'label', 'availability_reason', 'pre_pose_status']],
                            on=['source_id', 'sequence_id', 'label'], validate='one_to_one')
    if len(catalog) != int(receipt['catalog_csv_rows']) or len(accepted) != int(receipt['included_in_stage']):
        raise ValueError('Catalog join lost sequence identities')
    pose_data = accepted.merge(catalog[['sequence_id','source_id','label','csv_sha256']],
                               on=['sequence_id','source_id','label','csv_sha256'], validate='one_to_one')
    if len(pose_data) != len(accepted):
        raise ValueError('Annotations differ from reviewed inputs')
    catalog['group_id'] = catalog.source_id.map(groups)
    catalog['reviewed_pose'] = catalog.sequence_id.isin(pose_data.sequence_id)
    catalog['decodable'] = catalog.source_id.map(uploads.set_index('source_id').current_decodable)
    samples, masks, clocks, windows, counts = [], [], [], [], {}
    for row in pose_data.itertuples(index=False):
        xy, confidence, frames, times = verified_load(row)
        count = Counter()
        for indexes, grid in grid_spans(frames, times):
            for start in range(0, len(grid) - FRAMES + 1, STRIDE):
                ix = indexes[start:start+FRAMES]
                count['candidate'] += 1
                if np.any(np.diff(ix) <= 0) or max(abs(times[ix] - grid[start:start+FRAMES])) > .05:
                    count['clock_tolerance'] += 1
                    continue
                try:
                    x, v, reason = supported_window(xy[ix], confidence[ix])
                except ValueError as error:
                    if str(error) != 'No valid torso scale in context prefix':
                        raise
                    reason = 'missing_torso'
                if reason:
                    count[reason] += 1
                    continue
                if not common_support(v[None])[0]:
                    count['distal_support'] += 1
                    continue
                count['quality_pass'] += 1
                samples.append(x)
                masks.append(v)
                clocks.append(times[ix])
                windows.append(dict(window_id=window_identity(row.sequence_id, frames[ix]), source_id=row.source_id,
                    sequence_id=row.sequence_id, label=row.label, view=row.camera_views, assistance=row.assistance,
                    group_id=groups[row.source_id], first_frame=frames[ix[0]], last_frame=frames[ix[-1]],
                    start_seconds=times[ix[0]], end_seconds=times[ix[-1]],
                    frame_numbers=json.dumps(frames[ix].tolist(), separators=(',', ':'))))
        counts[row.sequence_id] = count

    candidates = pd.DataFrame(windows)
    keep = []
    for _, rows in candidates.groupby('source_id'):
        last = -1
        for index, row in rows.sort_values(['last_frame','first_frame','sequence_id']).iterrows():
            if row.first_frame > last:
                keep.append(index)
                last = row.last_frame
    meta = candidates.loc[keep].reset_index(drop=True)
    meta['fold'] = assign_folds(meta)
    meta['focal'] = meta.label.isin(LABELS)
    window_counts = meta.groupby('sequence_id').size()
    catalog['kept_windows'] = catalog.sequence_id.map(window_counts).fillna(0).astype(int)
    counters = pd.DataFrame.from_dict(counts, orient='index').fillna(0).astype(int)
    catalog = catalog.join(counters, on='sequence_id')
    catalog[counters.columns] = catalog[counters.columns].fillna(0).astype(int)
    catalog['reason'] = np.select(
        [catalog.kept_windows.gt(0), catalog.quality_pass.gt(0), catalog.candidate.gt(0), catalog.reviewed_pose],
        ['included', 'source_time_overlap', 'no_window_passed_quality', 'too_short_or_fragmented_for_grid'],
        default=catalog.availability_reason)
    meta.to_csv(output / 'windows.csv', index=False)
    catalog.to_csv(output / 'sequences.csv', index=False)
    np.savez_compressed(output / 'windows.npz', x=np.stack(samples)[keep], valid=np.stack(masks)[keep],
                        times=np.stack(clocks)[keep])
    summaries = []
    for label, seqs in [('all',catalog),('five requested',catalog[catalog.label.isin(LABELS)]),*catalog.groupby('label')]:
        kept = seqs[seqs.kept_windows > 0]
        summaries.append(dict(label=label, annotated_sequences=len(seqs), annotated_uploads=seqs.source_id.nunique(),
                              decodable_sequences=int(seqs.decodable.sum()), reviewed_poses=int(seqs.reviewed_pose.sum()),
                              quality_sequences=int((seqs.quality_pass>0).sum()), candidates=int(seqs.candidate.sum()),
                              quality_windows=int(seqs.quality_pass.sum()), retained_sequences=len(kept),
                              retained_uploads=kept.source_id.nunique(), retained_groups=kept.group_id.nunique(),
                              retained_windows=int(kept.kept_windows.sum())))
    pd.DataFrame(summaries).to_csv(output / 'coverage.csv', index=False)
    ids = {name: sha256_file(output/name) for name in ('windows.npz','windows.csv','coverage.csv','sequences.csv')}
    record = dict(identity='draft04-boxed-native-10hz-disjoint-v1', upstream_release=receipt['identity'],
                  source_receipt_sha256=sha256_file(EVIDENCE/'full_receipt.json'), annotation_manifest_sha256=sha256_file(REPOSITORY/'data/gavd/source/manifest.json'),
                  source_inputs={n:receipt['evidence_sha256'][n] for n in inputs}, outputs=ids,
                  code_sha256=sha256_file(__file__), model_sha256=MODEL_HASH, candidate_count=len(candidates),
                  folds='shuffle sorted normal-bearing and other group lists separately, seed 271104, round robin',
                  time_rule='nearest measured presentation at nominal 10 Hz, maximum deviation 50 ms, no interpolation',
                  source_filter='earliest finish first, then first native frame, then sequence identity across each upload')
    (output / 'cohort_identity.json').write_text(json.dumps(record, indent=2)+'\n')
    return pd.DataFrame(summaries)
