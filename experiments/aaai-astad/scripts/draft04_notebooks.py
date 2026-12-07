"""Generate and execute each published notebook in a fresh Python 3.12 kernel."""
import argparse
import hashlib
import importlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
import nbformat
from nbclient import NotebookClient

BASE=Path(__file__).resolve().parents[1]
PUB=BASE/'docs/draft04'
NAMES={18:'cohort_and_observations',19:'training_masks_and_controls',20:'predicting_the_hidden_segment',21:'detecting_unusual_movement',22:'replication_and_manuscript_evidence'}
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def input_fingerprints(number):
    """Hash public observation/result ledgers and the worked raw window used by these cells."""
    from draft04_publication import EV, detection_folder
    model = EV/'prediction/full' if (EV/'prediction/full/new_run.json').is_file() else EV/'prediction'
    detector = detection_folder()/'seed_42'
    cohort = EV/'cohort'
    example = BASE/'artifacts/draft04/cohort/example.npz'
    dependencies = {
        18: [cohort/'sequences.csv',cohort/'folders.csv',cohort/'media_sources.csv',cohort/'example_trace.csv',example],
        19: [EV/'prediction/mask_audit.json',example],
        20: [EV/'prediction/archived_normal_losses.csv',EV/'prediction/archived_paired_replay.csv',model/'new_run.json',
             model/'new_paired_effects.csv',model/'new_normal_source_losses.csv',model/'new_worked_prediction.csv'],
        21: [detector/'run.json',detector/'recording_scores.csv',detector/'sequence_coverage.json',detector/'paired_intervals.csv'],
        22: [EV/'laboratory/preparation.json',EV/'laboratory/historical_matches.csv',EV/'laboratory/seed_42/summary.json',
             EV/'laboratory/seed_73/summary.json',EV/'prediction/archived_paired_replay.csv',detector/'metrics.json']}
    if number == 18:
        dependencies[18].extend(sorted(cohort.glob('full*unnel*.csv')))
    return {str(path.relative_to(BASE)):digest(path) for path in dependencies[number]}


def execute(numbers):
    if sys.version_info[:2]!=(3,12):
        raise ValueError('Use the Python 3.12 experiment environment')
    out=PUB/'notebooks'
    out.mkdir(exist_ok=True)
    ledger=PUB/'evidence/notebook_execution.json'
    runs=json.loads(ledger.read_text()) if ledger.exists() else {}
    with tempfile.TemporaryDirectory() as temp:
        kd=Path(temp)/'kernels/draft04'
        kd.mkdir(parents=True)
        (kd/'kernel.json').write_text(json.dumps(dict(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='Python 3.12 (ASTAD)',language='python')))
        os.environ['JUPYTER_PATH']=temp+os.pathsep+os.environ.get('JUPYTER_PATH','')
        for n in numbers:
            source=importlib.import_module(f'draft04_nb{n}')
            nb=nbformat.v4.new_notebook(cells=source.cells(),metadata={'kernelspec':{'display_name':'Python 3.12','language':'python','name':'python3'}})
            for i,c in enumerate(nb.cells):
                c.id=f'nb{n}-cell-{i:02d}'
            t=time.perf_counter()
            NotebookClient(nb,timeout=1200,kernel_name='draft04',resources={'metadata':{'path':str(BASE)}}).execute()
            target=out/f'{n}_{NAMES[n]}.ipynb'
            nbformat.write(nb,target)
            code=[c for c in nb.cells if c.cell_type=='code']
            assert all(c.execution_count is not None and not any(o.output_type=='error' for o in c.outputs) for c in code)
            runs[str(n)]=dict(source=digest(Path(source.__file__)),runner=digest(Path(__file__)),input_ledgers_and_examples=input_fingerprints(n),output=digest(target),duration_seconds=round(time.perf_counter()-t,2),python=sys.version.split()[0],code_cells=len(code),saved_outputs=sum(len(c.outputs) for c in code),command=f'.venv/bin/python scripts/draft04_notebooks.py {n}',working_directory='experiments/aaai-astad')
            ledger.write_text(json.dumps(runs,indent=2,sort_keys=True)+'\n')
            print(n, runs[str(n)],flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('numbers',nargs='*',type=int,default=list(NAMES))
    execute(parser.parse_args().numbers)
