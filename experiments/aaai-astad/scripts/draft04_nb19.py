"""Cell source for notebook 19."""
from nbformat.v4 import new_code_cell as code, new_markdown_cell as md


def cells():
    return [
        md("""# 19. Training masks and controls

A blank ankle point in a video leaves two questions. Which joints remain visible, and which hidden points have a measured answer? Here we change the first question while keeping the underlying person, time axis and answers fixed. We use the newly decoded normal recording from notebook 18."""),
        code("""from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

here = Path.cwd().resolve()
study = next(p for d in (here, *here.parents) for p in (d, d / 'experiments/aaai-astad') if (p / 'aaai_gait/masking.py').is_file())
sys.path.insert(0, str(study))
from aaai_gait.draft04_masks import evaluation_banks, exchange_distal, displacement_ranks, mask_audit
from aaai_gait.masking import core_masks
from aaai_gait.model import JOINT_INDICES
from aaai_gait.data import normalize_window
from aaai_gait.retained_prediction import build_features, eligibility, patches

example = np.load(study / 'artifacts/draft04/cohort/example.npz', allow_pickle=False)
x = example['normalized_window'][None]
p = patches(x)
valid = np.isfinite(p[0]).all(axis=1)
print('Recording', str(example['source_id']), ' • Sequence', str(example['sequence_id']))
print('Complete four-sample joint tokens:', valid.sum(), 'of', len(valid))"""),
        md("""Both masks below hide 64 of 128 joint-time tokens. Each token contains four consecutive samples of one joint. In the left panel, the knee, ankle, heel and forefoot on one side disappear together for eight samples. The right panel swaps ankles between sides and does the same for the forefeet. In this drawing, those joints occupy rows. The scored positions move with the mask. The measurements stay in place."""),
        code("""banks = evaluation_banks()
original, exchanged = banks['grouped'], banks['exchanged']
joints = list(JOINT_INDICES)
labels = ['L shoulder', 'R shoulder', 'L elbow', 'R elbow', 'L wrist', 'R wrist', 'L hip', 'R hip',
          'L knee', 'R knee', 'L ankle', 'R ankle', 'L heel', 'R heel', 'L forefoot', 'R forefoot']
fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True, layout='constrained')
for ax, bank, title in zip(axes, (original, exchanged), ('Grouped leg', 'Ankles and forefeet exchanged')):
    hidden = bank.hidden[0].reshape(8, 16)
    core = bank.targets[0].reshape(8, 16)
    print(title, '• core joints', [joints[i] for i in np.flatnonzero(core[0])])
    # A cell can be hidden by design even if the recording never yielded its coordinates.
    picture = np.where(core, 2, hidden.astype(int))
    ax.imshow(picture.T, aspect='auto', interpolation='nearest',
              cmap=plt.matplotlib.colors.ListedColormap(['#f8f8f5', '#95b5c7', '#b3502b']), vmin=0, vmax=2)
    t, j = np.nonzero(~valid.reshape(8, 16))
    ax.scatter(t, j, s=8, marker='x', c='black', linewidths=.6)
    ax.set(title=title, xlabel='Four-sample patch', yticks=np.arange(16), yticklabels=labels)
plt.show()
print('Pale cells are visible, blue cells are hidden, and rust cells are scored. A cross marks a naturally incomplete token.')"""),
        md("""The exchange changes eight of the sixteen possible anatomical cores. Torso and arm cores stay in place. Every token has probability 1/16 of entering the original core. Given that it misses the core, its chance of entering the random fill is 56/120. Together these probabilities give a hiding probability of one half. A realized sample has small deviations around that value."""),
        code("""audit = mask_audit()
print({k: v for k, v in audit.items() if k != 'banks'})
assert audit['analytic_probability'] == .5 and audit['changed_cores'] == 8
assert audit['fixed_budget'] and audit['equal_time_and_joint_type_counts']
assert np.array_equal(exchange_distal(exchanged.hidden), original.hidden)
assert np.array_equal(exchange_distal(original.targets), exchanged.targets)
assert np.all(core_masks('A').sum(axis=0) == 1)
records = []
for name, bank in banks.items():
    for index, (hidden, target) in enumerate(zip(bank.hidden, bank.targets)):
        keys = np.flatnonzero(target & np.isin(np.arange(128) % 16, np.arange(8, 16)))
        batch = build_features(np.repeat(p, len(keys), axis=0), np.tile(hidden, (len(keys), 1)), keys)
        ok = eligibility(batch.support, 'historical_own' if name == 'scattered' else 'paired_legs')
        # Check each target against its original, unpermuted same-side XY values.
        np.testing.assert_allclose(batch.target, p[0, keys], equal_nan=True)
        for k, good in zip(keys, ok):
            records.append((name, 'left' if k % 2 == 0 else 'right', int(good)))
table = pd.DataFrame(records, columns=['bank', 'side', 'usable'])
display(table.groupby(['bank', 'side']).usable.agg(requested='size', usable='sum'))"""),
        md("""A predictor must give the same input features when a hidden answer changes. We replace every hidden coordinate in the normalized example with a conspicuously large number. The scoring copy still holds the original answer. This test keeps the shared pelvis and torso reference fixed. Notebook 21 tests the full detector from raw measurements with those anchors visible."""),
        code("""hidden = original.hidden[:1]
key = np.flatnonzero(original.targets[0])[:1]
before = build_features(p.copy(), hidden, key)
perturbed = p.copy()
perturbed[hidden] = 1_000_000
after = build_features(perturbed, hidden, key)
for name in ('own', 'both'):
    np.testing.assert_array_equal(before.residual(name), after.residual(name))
print('Own-leg and both-leg features are identical after replacing the hidden answers.')"""),
        md("""The motion-weighted control changes training alone. It ranks the distance traveled by a joint over the three adjacent increments in a patch, then uses that rank as the logarithm of its sampling weight. Ties receive their average rank, and incomplete patches receive the middle rank. We compare this with the same finished masks reassigned among fitting-normal recordings. Evaluation masks come from the fixed banks above.

A moving camera also moves image coordinates. The next calculation adds a horizontal translation of 120 pixels per second to this recording. Pelvis centering should remove that translation. Perspective changes and rotations can still alter the measurements."""),
        code("""from scipy.stats import spearmanr
raw = example['raw_window'].copy()
translated = raw.copy()
translated[:, :, 0] += (example['time_seconds'] - example['time_seconds'][0])[:, None] * 120
for label, a, b in [('image pixels', raw, translated),
                    ('pelvis-centered torso units', normalize_window(raw), normalize_window(translated))]:
    ra, rb = displacement_ranks(a[None])[0], displacement_ranks(b[None])[0]
    present = np.isfinite(patches(a[None])[0]).all(axis=-1)
    print(label, '• rank correlation on', present.sum(), 'complete tokens:',
          round(float(spearmanr(ra[present], rb[present]).statistic), 5))""")
    ]
