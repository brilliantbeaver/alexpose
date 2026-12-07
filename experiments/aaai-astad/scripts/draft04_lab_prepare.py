"""Prepare nonoverlapping laboratory windows before fitting or ranking."""
from pathlib import Path
import hashlib
import json
import re
import shutil
import zipfile
import argparse
import time
import numpy as np
import pandas as pd
from aaai_gait.external_iteration02 import extract_angles, participant_roles
from aaai_gait.external_data import FILES, _archive_rows

BASE = Path(__file__).resolve().parents[1]
INPUT = BASE / 'artifacts/draft04/laboratory/input'
PREP = INPUT.parent / 'preparation'
OUT = BASE / 'docs/draft04/evidence/laboratory'
MATCH_HASH = 'd808af2474fd850ca640d4e696ca29a9f795273d058f8d15d729e90bdc4ade80'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(matched):
    start = time.perf_counter()
    PREP.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if matched is not None:
        if sha(matched) != MATCH_HASH:
            raise ValueError('Unexpected archived demographic match ledger')
        pd.read_csv(matched)[['source_id','pair_id','outer_fold']].to_csv(OUT/'historical_matches.csv',index=False)
    ids = pd.read_csv(OUT/'historical_matches.csv')
    assert len(ids) == 90 and ids.source_id.is_unique
    records, windows, metadata = [], [], []
    hashes = {}
    for spec in FILES:
        group = spec['group']
        path = INPUT / f'{group}.zip'
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'md5').hexdigest() != spec['md5'] or path.stat().st_size != spec['size']:
                raise ValueError('Published archive fingerprint mismatch')
        hashes[group] = sha(path)
        with zipfile.ZipFile(path) as archive:
            candidates = {}
            for row in _archive_rows(spec, archive):
                trial = Path(row['member']).stem
                pattern = r'SUBJ\d+\s*\((\d+)\)' if group == 'healthy' else r'BWA[\s_(\-]*(\d+)\)?'
                m = re.fullmatch(pattern, trial, re.I)
                if m and int(m[1]) > 0:
                    candidates.setdefault(row['participant_id'], []).append(row['member'])
            if len(candidates) != (138 if group == 'healthy' else 50):
                raise ValueError('Trial selections incomplete')
            for pid, members in sorted(candidates.items()):
                member = min(members)
                file = PREP / 'selected' / group / pid.split(':')[1] / Path(member).name
                file.parent.mkdir(parents=True,exist_ok=True)
                with archive.open(member) as src, file.open('wb') as dst:
                    shutil.copyfileobj(src,dst)
                x, seconds, audit = extract_angles(file)
                count = 0
                for k in range(0,len(x)-31,32):
                    w = x[k:k+32]
                    v = np.isfinite(w.reshape(8,4,6)).all(1)
                    if v.mean() < .75 or min(v[:4].mean(),v[4:].mean()) < .5:
                        continue
                    metadata.append(dict(source_id=pid, sequence_id=pid, window_index=len(windows), start=k, seconds=seconds[k],label='normal' if group=='healthy' else 'stroke'))
                    windows.append(w)
                    count += 1
                records.append(dict(participant_id=pid,group=group,binary_label=int(group=='stroke'),member=member,sha256=sha(file),windows=count,**audit))
    registry = pd.DataFrame(records)
    roles = participant_roles(registry[registry.windows.gt(0)])
    # The historical matches have fixed folds. Fail if the eligible population changed its assignments.
    check = ids.merge(roles[['source_id','outer_fold']],on='source_id',validate='one_to_one')
    if len(check)!=len(ids) or not check.outer_fold_x.eq(check.outer_fold_y).all():
        raise ValueError('Participant roles drifted from the frozen age/sex matches')
    registry.to_csv(OUT/'trial_inventory.csv',index=False)
    roles.to_csv(OUT/'participant_roles.csv',index=False)
    pd.DataFrame(metadata).to_csv(PREP/'windows.csv',index=False)
    np.save(PREP/'angles.npy',np.stack(windows))
    record = dict(archives=hashes,published_md5={s['group']:s['md5'] for s in FILES},
                  inputs={str(p.relative_to(BASE)):sha(p) for p in [OUT/'trial_inventory.csv',OUT/'participant_roles.csv',OUT/'historical_matches.csv',PREP/'windows.csv',PREP/'angles.npy']},
                  producer=sha(Path(__file__)),seconds=time.perf_counter()-start,participants=len(roles),windows=len(windows))
    (OUT/'preparation.json').write_text(json.dumps(record,indent=2)+'\n')
    print(record)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--historical-matched-scores',type=Path)
    prepare(parser.parse_args().historical_matched_scores)
