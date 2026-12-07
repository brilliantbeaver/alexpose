"""Read the row-backed evidence used by notebooks, manuscript and tutorial."""
import json
from pathlib import Path
import pandas as pd

BASE=Path(__file__).resolve().parents[1]
PUB=BASE/'docs/draft04'
EV=PUB/'evidence'
FOCAL=['parkinsons','stroke','cerebral palsy','myopathic']
LABELS={'clean':'Clean input','visible':'Visible only','interpolation':'Interpolation','own_A':'Own leg','both_A':'Both legs, anatomical','both_X':'Both legs, exchanged','nuisance':'View and missingness'}


def read(path):
    return json.loads(path.read_text())


def lab_summary(seed=42):
    return read(EV/f'laboratory/seed_{seed}/summary.json')


def detection_folder():
    choices=[EV/'detection/full',EV/'detection',EV/'detection/corrected_focal',EV/'detection/reduced_focal']
    return next((p for p in choices if (p/'seed_42/metrics.json').exists()),choices[1])


def evidence_tables():
    archive=pd.read_csv(EV/'prediction/archived_paired_replay.csv',dtype={'outer_fold':str})
    archive=archive.loc[archive.outer_fold.eq('all'),['dataset','bank','contrast','count','comparator_mean_mse','candidate_mean_mse','relative_mse_reduction','relative_ci_low','relative_ci_high']]
    lab=lab_summary()
    angles=pd.DataFrame([dict(method=LABELS[m],participants=lab['test'],AUROC=v['weighted_auroc'],matched_AUROC=lab['matched_metrics'][m]['weighted_auroc']) for m,v in lab['metrics'].items()])
    tables={'Historical completion':archive,'Laboratory gap challenge':angles}
    path=detection_folder()/'seed_42/metrics.json'
    if path.is_file():
        rows=[]
        for r in read(path):
            for method,v in r.get('metrics',{}).items():
                rows.append(dict(endpoint=r['endpoint'],method=method,normal=r['normals'],abnormal=r['abnormal'],AUROC=v['auroc'],AP=v['average_precision'],prevalence=r['abnormal']/(r['abnormal']+r['normals'])))
        if rows: tables['Recording gap challenge']=pd.DataFrame(rows)
    return tables
