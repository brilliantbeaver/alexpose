"""Verify the integrated document identity and compare headline text with source rows."""
import argparse
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

EXP=Path(__file__).resolve().parents[4]
PKG=EXP/'docs/draft04'
E=PKG/'evidence'
R=E/'review'


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def check(expected):
    manifest=json.loads((E/'revision.json').read_text()); changed=[]
    for name,digest in manifest['sha256'].items():
        path=EXP/name
        if not path.is_file() or sha(path)!=digest:changed.append(name)
    assert not changed, changed
    actual=hashlib.sha256(json.dumps(manifest['sha256'],sort_keys=True).encode()).hexdigest()
    assert actual==expected==manifest['revision']
    paper=PKG/'manuscript.pdf';md=(PKG/'manuscript.md').read_text()
    pdf=subprocess.check_output(['pdftotext','-raw',str(paper),'-'],text=True);pages=pdf.split('\f');pages=[p for p in pages if p.strip()];assert len(pages)==7
    assert 'Anonymous submission' in pages[0]
    assert not re.search(r'(\?\?|pmui@|/Users/|github\.com/)',pdf,re.I)
    references=[i for i,t in enumerate(pages,1) if re.search(r'^References$',t,re.M)];assert references==[6]
    metadata=subprocess.check_output(['pdfinfo',str(paper)],text=True)
    assert 'Author:' not in metadata or 'Author:          Anonymous' in metadata
    hist=pd.read_csv(E/'historical/sequence_membership.csv'); scores=pd.read_csv(E/'historical/video_scores.csv');joined=hist.merge(scores,on='source_id',validate='many_to_one');hn=joined.query('binary_label==0')
    assert hn.sequence_id.nunique()==135 and hn.source_id.nunique()==28
    assert joined[joined.focal_eligible].sequence_id.nunique()==457
    early=json.loads((R/'original_focal_independent_replay.json').read_text());h=early['archives'];interval=json.loads((R/'media_and_interval.json').read_text())['realizable_interval']
    video=json.loads((R/'full_detector_42.json').read_text())['endpoints']['focal']; strict=json.loads((R/'full_detector_42_strict.json').read_text())['endpoints']['focal']
    data=json.loads((R/'full_sequence_counts.json').read_text()); seq=data['42_sequence']['results']['focal'];sseq=data['42_strict']['results']['focal']; lab=json.loads((R/'full_laboratory_replay.json').read_text());l=lab['42']['effect']['published']
    abstract=md.split('abstract: |',1)[1].split('---',1)[0];conclusion=md.split('# Conclusion',1)[1]
    expected_video=[f"{video['delta']:.3f}",*(f'{n:.3f}' for n in video['ci_2000'])]
    expected_lab=[f"{l['difference']:.3f}",*(f'{n:.3f}' for n in l['interval'])]
    for section in (abstract,conclusion):
        for value in [str(hn.sequence_id.nunique()),str(seq['intervals']),str(seq['all_eight']),str(lab['eligible']),*expected_video,*expected_lab]:assert value in section,value
    for value in [f"{100*h['E_leg']['both_vs_own']:.1f}%",f"{100*h['E_leg']['anatomical_vs_uniform']:.1f}%",*(f'{100*v:.1f}%' for v in interval),str(h['lab_completion']['wins']),str(h['lab_completion']['n']),str(video['recordings']),f"{video['auroc']['visible']:.3f}",f"{video['auroc']['both_A']:.3f}"]:assert value in abstract,value
    assert str(sseq['all_eight']) in md and f"{strict['delta']:.3f}" in md
    for name,part in [('abstract',pages[0]),('conclusion',pages[4])]:
        for value in [str(seq['intervals']),str(seq['all_eight']),*expected_video,*expected_lab]:assert value in part,(name,value)
    notebooks={}
    for path in sorted((PKG/'notebooks').glob('*.ipynb')):
        nb=json.loads(path.read_text()); cells=[c for c in nb['cells'] if c['cell_type']=='code']; assert all(c['execution_count'] is not None for c in cells)
        assert not any(v['output_type']=='error' for cell in cells for v in cell['outputs'])
        notebooks[path.name]=dict(code_cells=len(cells),saved_outputs=sum(len(c['outputs']) for c in cells))
        assert notebooks[path.name]['saved_outputs']>0
    result=dict(utc=datetime.now(timezone.utc).isoformat(),revision=actual,checked_sha256=len(manifest['sha256']),revision_json_sha256=sha(E/'revision.json'),paper_sha256=sha(paper),pages=len(pages),references_begin_on_page=references[0],anonymous_byline=True,historical_sequences_normal=135,historical_focal_sequences=457,full_focal_scheduled=seq['intervals'],full_focal_finite_all_eight=seq['all_eight'],full_strict_focal_finite_all_eight=sseq['all_eight'],focal_difference_and_limits=expected_video,laboratory_difference_and_limits=expected_lab,notebooks=notebooks,review_code_sha256=sha(Path(__file__)))
    (R/'exact_revision_receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(actual,len(manifest['sha256']),len(pages))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('revision');check(p.parse_args().revision)
