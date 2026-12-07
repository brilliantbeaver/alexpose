"""Generate and execute the cohort, extraction and forecast transport tutorial."""
from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient


PROJECT = Path(__file__).resolve().parents[1]
book = nb.v4.new_notebook()
md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
book.cells = [
md("""# 28. Which recordings support a gait forecast?

A forecast can improve on a held-out recording of normal walking and still fail when the recording setup or movement changes. This notebook follows an annotated walking sequence through the actual Ambient extractor, rebuilds the evaluation cohort from the reviewed native poses, and measures how a normal-trained posture forecast behaves across all twelve GAVD folders. Run it from the worldmodels experiment in an environment with the project dependencies, local reviewed pose release, original example video and pinned pose model."""),
code("""from pathlib import Path
import json
import sys
import tempfile
import numpy as np
import pandas as pd
from IPython.display import display
from worldmodels.draft04_coverage import ASTAD, EVIDENCE, OUTPUT, REPOSITORY, prepare
from worldmodels.draft04_coverage_transport import run
from worldmodels.data import sha256_file
sys.path.insert(0, str(ASTAD))
from aaai_gait.data import extract_sequence

catalog = pd.read_csv(EVIDENCE / 'sequences.csv').set_index('sequence_id')
accepted = pd.read_csv(EVIDENCE / 'full_accepted_sequences.csv').set_index('sequence_id')
example = 'cljo2wwu7001a3n6ljmqm39l6'
row = catalog.loc[example].to_dict()
row.update(sequence_id=example, csv_path=REPOSITORY / row['csv_path'])
source = accepted.loc[example]
video = REPOSITORY / source.video_path
assert sha256_file(video) == source.video_sha256
annotations = pd.read_csv(row['csv_path']).sort_values('frame_num')
display(annotations[['id','seq','frame_num','cam_view','gait_pat']].iloc[[0,-1]])"""),
md("""## Re-extract one walking sequence

The first and last rows select the person and native frame span. The video decoder counts frames from zero, so annotation frame 16 means decoded frame 15. The producer scales each annotated bounding box to the decoded image dimensions and adds a 5% margin. Ambient estimates 33 BlazePose landmarks from the RGB crop. Adding the crop origin returns each estimate to full-image pixel coordinates. Here we run inference on the original 96 frames and compare the output with the cached raw poses. This is the previously documented worked example, chosen independently of forecast accuracy."""),
code("""with tempfile.TemporaryDirectory() as scratch:
    fresh_path = extract_sequence(row, video, scratch, frame_number_base=1,
                                  model_path=REPOSITORY / 'data/models/pose_landmarker_full.task')
    with np.load(fresh_path) as fresh, np.load(ASTAD / source.pose_path) as saved:
        np.testing.assert_array_equal(fresh['frame_numbers'], annotations.frame_num)
        coordinates = fresh['raw_xy']
        np.testing.assert_allclose(coordinates, saved['raw_xy'], rtol=0, atol=0, equal_nan=True)
        np.testing.assert_array_equal(fresh['confidence'], saved['confidence'])
        print(f'{len(coordinates)} annotated frames, {np.isfinite(coordinates).any(axis=(1,2)).sum()} with a pose. Raw coordinates and confidence match the cache.')"""),
md("""## Rebuild the panel from native observations

The original annotation inventory supplies one file per sequence. The source snapshot under `data/gavd/source` stores the same records and is excluded from the inventory. The preparation checks every accepted pose and presentation-clock file against the review receipt. For each 10 Hz query it takes the nearest available native presentation within 50 ms. Both hips must be visible to center a frame on the pelvis. The median observed torso length over the sixteen past observations sets the spatial scale.

Each candidate needs at least 70% valid joints separately in the past and future and enough observed targets on each leg. This future-availability rule defines retrospective scoring eligibility. Predictions receive only the past. Among quality-passing windows, we retain the earliest finishing interval in each upload and discard candidates intersecting its native-frame span. Thus two test examples from the same upload cannot share source time. The audit table includes short intervals, unresolved person identity and unavailable video."""),
code("""with tempfile.TemporaryDirectory() as scratch:
    replay = Path(scratch)
    coverage = prepare(replay)
    for name in ['sequences.csv', 'windows.csv', 'coverage.csv']:
        assert sha256_file(replay / name) == sha256_file(OUTPUT / name)
    with np.load(replay / 'windows.npz') as a, np.load(OUTPUT / 'windows.npz') as b:
        for key in ['x','valid','times']:
            np.testing.assert_array_equal(a[key], b[key])
display(coverage[['label','annotated_sequences','reviewed_poses','retained_sequences',
                  'retained_windows','retained_uploads','retained_groups']])"""),
code("""seqs = pd.read_csv(OUTPUT / 'sequences.csv')
display(seqs.groupby(['reason']).size().rename('sequences').to_frame())
meta = pd.read_csv(OUTPUT / 'windows.csv')
for _, rows in meta.groupby('source_id'):
    ordered = rows.sort_values('first_frame')
    assert np.all(ordered.first_frame.to_numpy()[1:] > ordered.last_frame.to_numpy()[:-1])
assert meta.groupby('group_id').fold.nunique().max() == 1
with np.load(OUTPUT / 'windows.npz') as panel:
    i = meta.index[meta.sequence_id.eq(example)][0]
    time = panel['times'][i]
    print('Example input and target shapes:', panel['x'][i,:16].shape, panel['x'][i,16:].shape)
    print('Measured forecast offsets (seconds):', (time[16:] - time[15]).round(3))"""),
md("""## Fit on normal groups and forecast other recordings

A ridge regression learns the displacement of each future leg joint from the latest available bilateral leg posture. Persistence repeats that posture. Both methods receive the same input ending time and are scored on the same observed targets. Related recordings always share a fold. Each fold trains on the remaining normal groups. We average squared coordinate errors within each leg, then average the legs. Windows count equally within sequence, sequences within upload, and uploads within recording group. This limits the influence of long recordings. A paired bootstrap resamples groups while conditioning on these fits.

All twelve annotation names retain their original meaning. An exercise recording, for example, provides a transfer context without assigning disease status. The panel of groups absent from draft03 tests additional recordings from the same catalog."""),
code("""import shutil
with tempfile.TemporaryDirectory() as scratch:
    replay = Path(scratch)
    for name in ['cohort_identity.json','windows.csv','windows.npz','sequences.csv']:
        shutil.copyfile(OUTPUT / name, replay / name)
    transport = run(replay)
    saved = pd.read_csv(OUTPUT / 'transport.csv')
    pd.testing.assert_frame_equal(transport, saved, rtol=1e-10, atol=1e-12)
display(transport.loc[:4,['panel','groups','persistence_mse','posture_mse','difference','ci_low','ci_high']].round(4))
print('Positive paired differences favor the learned forecast. Units are squared prefix-torso lengths.')"""),
md("""The posture forecast improves on persistence for most held-out normal recording groups. Its average improvement is uncertain across the four focal conditions, and its mean error increases in the seven additional contexts. These groups include different recording views, movement tasks and levels of assistance. GAVD does not provide enough patient or site information to attribute a difference to a neurological mechanism. The cohort table identifies where observations are scarce and which recordings could enter a prospective validation.""")]
book.cells.extend([
md("""## What changes if each camera direction counts equally?

This post hoc check asks whether the average gain changes when front, back, left-side and right-side annotations each receive one quarter of the weight. We restrict the comparison to unambiguous single-view labels. The protocol was written after seeing the main result and before calculating these panel-specific estimates. The bootstrap samples the same groups across all views in a panel, preserving a group's contribution wherever it appears."""),
code("""from worldmodels.draft04_coverage_view import estimate
with tempfile.TemporaryDirectory() as scratch:
    replay = Path(scratch)
    for name in ['view_standardization_protocol.json','transport_identity.json','cohort_identity.json',
                 'transport_windows.csv','windows.csv']:
        shutil.copyfile(OUTPUT / name, replay / name)
    cells, standardized = estimate(replay)
    pd.testing.assert_frame_equal(standardized, pd.read_csv(OUTPUT / 'view_standardized.csv'))
display(cells.pivot(index='panel', columns='view', values='groups'))
display(standardized[['panel','eligible_windows','excluded_windows','equal_view_gain','ci_low','ci_high']].round(4))"""),
md("""The normal-group forecast advantage persists under equal view weights. In the seven additional contexts, the direction still favors persistence but the interval now includes zero. Camera distance, zoom, walking task and support remain heterogeneous within each labeled direction. Changing weights therefore provides a sensitivity analysis with an explicit target composition.""")])
book.cells.extend([
md("""## Can disjoint windows still carry more than one folder label?

Selecting nonoverlapping intervals prevents repeated native time within an upload. Two annotations can still describe the same interval with different folder labels. We compare every retained inclusive native-frame interval with every other-label annotation in its upload, including annotations whose poses did not pass the quality gates. The ledger keeps both sequence identities and the frame intersection. A post hoc sensitivity excludes all such windows. A second sensitivity removes exercise from the additional-context comparison to show how its composition affects the average."""),
code("""from worldmodels.draft04_coverage_overlap import overlaps
intersections = overlaps(meta, seqs)
saved = pd.read_csv(OUTPUT / 'cross_label_intersections.csv')
pd.testing.assert_frame_equal(intersections.reset_index(drop=True), saved)
display(intersections.groupby(['source_id','label','label_other']).window_id.nunique().rename('windows').to_frame())
changes = pd.read_csv(OUTPUT / 'cross_label_transport.csv')
display(changes.iloc[:5][['panel','windows','groups','difference','ci_low','ci_high']].round(4))
composition = pd.read_csv(OUTPUT / 'exercise_transport_sensitivity.csv')
display(composition.loc[composition.analysis=='original panel',['panel','groups','difference','ci_low','ci_high']].round(4))"""),
md("""The 42 overlapping windows all come from one upload annotated both abnormal and cerebral palsy. Removing them leaves every normal training and evaluation window intact. The six additional contexts that remain after excluding exercise favor the learned posture forecast on average, whereas the full seven-context panel favors persistence. Both estimates are specific to their mixture of recordings.""")])
book.metadata.kernelspec = dict(name='python3', display_name='Python 3', language='python')
if __name__ == '__main__':
    target = PROJECT / '28_gavd_coverage_and_transport.ipynb'
    NotebookClient(book, timeout=300, kernel_name='python3',
                   resources={'metadata': {'path': str(PROJECT)}}).execute()
    nb.write(book, target)
