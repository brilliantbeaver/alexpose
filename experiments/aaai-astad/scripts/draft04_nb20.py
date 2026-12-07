"""Cell source for notebook 20."""
from nbformat.v4 import new_code_cell as code, new_markdown_cell as md


def cells():
    return [
        md("""# 20. Predicting a hidden leg segment

We first recover a published comparison from one row per recording. Then we compare the new training masks on three evaluation banks. In every comparison, a smaller mean squared error means that a predictor placed the missing measurements closer to their observed positions."""),
        code("""from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
here = Path.cwd().resolve()
study = next(p for d in (here, *here.parents) for p in (d, d / 'experiments/aaai-astad') if (p / 'aaai_gait/masking.py').is_file())
sys.path.insert(0, str(study))
evidence = study / 'docs/draft04/evidence/prediction'
old = pd.read_csv(evidence / 'archived_normal_losses.csv')
grouped = old.query("bank == 'E_leg' and policy == 'U'").sort_values('source_id')
assert len(grouped) == grouped.source_id.nunique() == 28
means = grouped[['loss_own', 'loss_both']].mean()
print('Random-trained predictors on grouped gaps')
print('Mean error in squared torso units:', means.to_dict())
print('Relative reduction:', f'{(1 - means.loss_both / means.loss_own):.1%}')
audit = pd.read_csv(evidence / 'archived_paired_replay.csv').query("outer_fold == 'all'")
display(audit[['dataset','bank','contrast','count','relative_mse_reduction','relative_ci_low','relative_ci_high',
               'units_with_lower_candidate_mse']])"""),
        md("""Each dot below represents one normal recording from its original held-out fold. The horizontal coordinate gives the both-leg predictor's error with random training. The vertical coordinate gives its error after anatomical training. A point below the diagonal means that anatomical training lowered that recording's error. The grouped task has 27 such recordings out of 28. The scattered task has 16. The interval for the change on scattered gaps includes zero."""),
        code("""fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout='constrained')
for ax, (bank, title) in zip(axes, [('E_leg', 'Grouped gaps'), ('U', 'Scattered gaps')]):
    pair = old[old.bank.eq(bank)].pivot(index='source_id', columns='policy', values='loss_both')
    top = max(pair.U.max(), pair.A.max()) * 1.05
    ax.plot([0,top], [0,top], color='gray', lw=1)
    ax.scatter(pair.U, pair.A, color='#22627c', alpha=.8)
    ax.set(xlim=(0,top), ylim=(0,top), aspect='equal', xlabel='Random training', ylabel='Anatomical training', title=title)
fig.suptitle('Mean squared error in torso-scaled image coordinates')
plt.show()"""),
        md("""For the new comparison, the anatomical and exchanged training masks share the exact source draws, window draws, amount of hiding, joint types and durations. As before, a ridge model first uses the target leg to make a prediction. A second model then estimates how that prediction should change using either extra information from the target leg or visible information from both legs. Model selection uses grouped internal splits of the fitting normals. The following results use a separate run identity."""),
        code("""fit_dir = evidence / 'full' if (evidence / 'full/new_run.json').exists() else evidence
release = fit_dir / 'new_run.json'
new = json.loads(release.read_text()) if release.exists() else {}
if 'run_id' in new:
    run = study / 'artifacts/draft04/prediction' / new['run_id']
    print('Run', new['run_id'], '•', new['coverage'])
    losses = pd.read_csv(fit_dir / 'new_normal_source_losses.csv')
    print('Fitted policies:', sorted(losses.policy.unique()), '• training seeds:', sorted(losses.seed.unique()))
    effects_file = fit_dir / 'new_paired_effects.csv'
    if effects_file.is_file():
        display(pd.read_csv(effects_file))
    primary = losses[losses.seed.eq(42)]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), layout='constrained')
    for ax, name in zip(axes, ('grouped','exchanged','scattered')):
        pair = primary[primary.bank.eq(name)].pivot(index='source_id',columns='policy',values='loss_both')
        ax.scatter(pair.X, pair.A, color='#22627c')
        top = pair[['A','X']].to_numpy().max() * 1.05
        ax.plot([0, top], [0, top], color='gray', lw=1)
        ax.set(xlabel='Exchanged training', ylabel='Anatomical training', title=f'{name.capitalize()} (n={len(pair)})',
               xlim=(0, top), ylim=(0,top), aspect='equal')
    fig.suptitle('Held-out normal error in squared torso units')
    plt.show()
else:
    print('No new four-fold loss file has been published.', new.get('reason', 'See the evidence index for the open prerequisite.'))"""),
        md("""The worked example follows a measured four-sample target. The alternatives use the same recording, time and landmarks. The table reports horizontal and vertical coordinates relative to the pelvis in torso units. A short trajectory can be completed accurately and still change the movement score of an entire recording in either direction."""),
        code("""example_path = fit_dir / 'new_worked_prediction.csv' if (fit_dir / 'new_worked_prediction.csv').is_file() else evidence / 'worked_prediction.csv'
example = pd.read_csv(example_path)
print(example[['scope', 'source_id', 'joint', 'side', 'patch', 'policy']].drop_duplicates().to_string(index=False))
display(example[['sample'] + [c for c in example.columns if c.endswith(('_x','_y'))]])
fig, ax = plt.subplots(figsize=(7, 3.5), layout='constrained')
for name, label in [('observed','Measured answer'),('base','Initial own-leg ridge'),('own','Own-leg correction'),('both','Both-leg correction')]:
    ax.plot(example['sample'], example[name+'_y'], marker='o', label=label)
if 'exchanged_y' in example:
    ax.plot(example['sample'], example.exchanged_y, marker='x', label='Both legs, exchanged training')
ax.set(xlabel='Sample within the hidden patch (15 Hz)', ylabel='Vertical coordinate (torso units)', xticks=range(4))
ax.legend(fontsize=8)
plt.show()"""),
    ]
