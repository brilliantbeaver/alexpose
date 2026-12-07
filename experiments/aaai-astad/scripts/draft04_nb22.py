from nbformat.v4 import new_code_cell as code, new_markdown_cell as md


def cells():
    return [
        md("""# 22. Replication with laboratory participants

The laboratory records both legs on the same clock. Here we can follow sagittal hip, knee and ankle angles in degrees for a known participant. We hide the knee and ankle on one side, keep both hips visible and calculate the movement score again. This notebook reopens a selected raw trial, repeats inference on all eligible participants and rebuilds the reported comparison. The two archive downloads and model-fitting commands are in the package README."""),
        code("""from pathlib import Path
import json, sys, hashlib, joblib
import pandas as pd
import numpy as np
from IPython.display import display
from threadpoolctl import threadpool_limits

here = Path.cwd().resolve()
study = next(p for d in (here, *here.parents) for p in (d, d/'experiments/aaai-astad') if (p/'aaai_gait/draft04_lab.py').exists())
sys.path.insert(0,str(study))
from aaai_gait import draft04_lab as lab
from aaai_gait.external_iteration02 import extract_angles, subset
from aaai_gait.iteration_scoring import ranking_metrics
pub = study/'docs/draft04/evidence/laboratory'
local = study/'artifacts/draft04/laboratory'
summary = json.loads((pub/'seed_42/summary.json').read_text())
prep = json.loads((pub/'preparation.json').read_text())
for p, h in prep['inputs'].items():
    assert hashlib.sha256((study/p).read_bytes()).hexdigest() == h
trials = pd.read_csv(pub/'trial_inventory.csv')
roles = pd.read_csv(pub/'participant_roles.csv')
display(trials.assign(eligible=trials.windows.gt(0)).groupby('group').agg(selected=('participant_id','size'), eligible=('eligible','sum'), nonoverlapping_windows=('windows','sum')))"""),
        md("""The first eligible trial in the inventory provides a trace back to the original C3D file. The parser checks the degree units and the channel identities. Each point below belongs to the same trial and frame clock."""),
        code("""import matplotlib.pyplot as plt
meta = pd.read_csv(local/'preparation/windows.csv')
x = np.load(local/'preparation/angles.npy')
trial = trials.loc[trials.windows.gt(0)].iloc[0]
path = local/'preparation/selected'/trial.group/trial.participant_id.split(':')[1]/Path(trial.member).name
assert hashlib.sha256(path.read_bytes()).hexdigest() == trial.sha256
raw,t,trace=extract_angles(path)
row = meta[meta.source_id.eq(trial.participant_id)].iloc[0]
np.testing.assert_allclose(raw[row.start:row.start+32],x[row.window_index],equal_nan=True)
shown,_,_,_=lab.challenge(x[[row.window_index]],0,8)
fig,ax=plt.subplots(figsize=(8,3))
for j,label in [(0,'Left hip'),(2,'Left knee'),(3,'Right knee')]:
    ax.plot(np.arange(32)/15,shown[0,:,j],marker='.',label=label)
ax.axvspan(8/15,16/15,color='#e4ba83',alpha=.25)
ax.set(xlabel='Time from window start (seconds)',ylabel='Flexion (degrees)',title=trial.participant_id)
ax.legend(ncol=3); plt.show()
print(trace)"""),
        md("""Each outer fold uses different healthy participants to fit the predictors and the twelve-descriptor movement score. Twenty other healthy participants are reserved in each fold. We apply every repair to a new copy of the same window. We calculate one distance for each scenario, then average the eight distances for each participant."""),
        code("""rows=[]
with threadpool_limits(limits=1):
    for fold in range(4):
        models, distance = joblib.load(local/summary['identity']/f'fold_{fold}.joblib')
        ids=roles.loc[roles[f'role_fold_{fold}'].eq('test'),'source_id']
        sx,sm=subset(x,meta,ids)
        for side in (0,1):
            for k in (0,8,16,24):
                series={m:distance.score(lab.descriptors(vals,sm)) for m,vals in lab.repairs(sx,side,k,models).items()}
                rows.append(pd.DataFrame(series).assign(side=side,start=k,fold=fold))
scores=pd.concat(rows).groupby('source_id')[list(summary['metrics'])].mean().reset_index()
saved=pd.read_csv(pub/'seed_42/participant_scores.csv').set_index('source_id').sort_index()
replay=scores.set_index('source_id').sort_index()
np.testing.assert_allclose(replay, saved[replay.columns],rtol=1e-9)
table=scores.merge(roles[['source_id','outer_fold','binary_label']],on='source_id',validate='one_to_one')
paired=lab.bootstrap(table)
assert abs(paired['difference']-summary['effect']['difference'])<1e-10
matched=table.merge(pd.read_csv(pub/'historical_matches.csv'),on=['source_id','outer_fold'])
print('Both-leg repair minus visible AUROC', paired)
print('Age- and sex-matched contrast',lab.bootstrap(matched,True))
display(pd.DataFrame({m:ranking_metrics(table,m) for m in replay.columns}).loc[['weighted_auroc','equal_fold_average_precision','n_sources','prevalence']].T)"""),
        md("""These are squared errors against originally measured angles. Endpoint interpolation can cover fewer targets because a gap at the start or end of a window has only one neighboring endpoint. The number of measured coordinates beside each mean makes that difference visible."""),
        code("""loss=pd.read_csv(pub/'seed_42/participant_errors.csv')
display(loss.groupby(['binary_label','method']).agg(mean_participant_MSE_deg2=('mse_deg2','mean'),participants_with_answers=('mse_deg2','count'),measured_coordinates=('coordinates','sum')))
for seed in (42,73):
    report=json.loads((pub/f'seed_{seed}/summary.json').read_text())
    print('Training seed',seed,'AUROC difference',round(report['effect']['difference'],5),'interval',report['effect']['interval'])"""),
        md("""The manuscript and slides draw their numerical tables from the same recording and participant evidence. Rebuilding the tables checks those links. The laboratory population comprises healthy adults and stroke survivors. Walking speed can differ between the groups even after matching age and sex."""),
        code("""sys.path.insert(0,str(study/'scripts'))
from draft04_publication import evidence_tables
for title, frame in evidence_tables().items():
    print(title)
    display(frame)"""),
    ]
