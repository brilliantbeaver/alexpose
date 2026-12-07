"""Verify the publication against its executed notebooks and its fitted inputs."""
import hashlib
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote
import nbformat
import numpy as np
import pandas as pd
from draft04_publication import BASE,PUB,EV,FOCAL,read,detection_folder

def check():
    checks={}
    links=[]
    for f in sorted(PUB.rglob('*.md')):
        for match in re.finditer(r'\]\(([^)]+)\)',f.read_text()):
            href=match[1].strip('<>').split('#')[0]
            if href and not re.match(r'\w+://',href):
                p=(f.parent/unquote(href)).resolve()
                if not p.exists() and p != EV/'package_validation.json':
                    links.append([str(f.relative_to(PUB)),href])
    checks['broken_public_markdown_links']=links
    exec_record=read(EV/'notebook_execution.json')
    for p in sorted((PUB/'notebooks').glob('*.ipynb')):
        nb=nbformat.read(p,as_version=4)
        n=p.name[:2]
        cells=[c for c in nb.cells if c.cell_type=='code']
        assert all(c.execution_count is not None and not any(o.output_type=='error' for o in c.outputs) for c in cells)
        assert exec_record[n]['output']==hashlib.sha256(p.read_bytes()).hexdigest()
        assert len(cells)==exec_record[n]['code_cells']
        assert exec_record[n]['runner']==hashlib.sha256((BASE/'scripts/draft04_notebooks.py').read_bytes()).hexdigest()
        for path,expected in exec_record[n]['input_ledgers_and_examples'].items():
            assert hashlib.sha256((BASE/path).read_bytes()).hexdigest()==expected, path
    checks['executed_notebooks']=sorted(exec_record)
    assert checks['executed_notebooks']==['18','19','20','21','22']
    for n in ('aaai2027.sty','aaai2027.bst'):
        assert (PUB/n).read_bytes()==(BASE/'docs/draft03/author_kit'/n).read_bytes()
    checks['paper_uses_submission_style']=r'\usepackage[submission]{aaai2027}' in (PUB/'manuscript.tex').read_text()
    pages=subprocess.check_output(['pdftotext','-layout',PUB/'manuscript.pdf','-'],text=True).split('\f')
    pages=[p for p in pages if p.strip()]
    ref=next(i for i,p in enumerate(pages,1) if re.search(r'(?m)^[ \t]*References(?:[ \t]{2,}|[ \t]*$)',p))
    checks['paper_pages']=len(pages)
    checks['references_begin_on_page']=ref
    assert ref<=8 and len(pages)<=9 and len(pages)-ref+1<=2
    assert 'Anonymous submission' in pages[0]
    assert 'Limits of Cross-Leg Reconstruction for Gait Anomaly Detection' in ' '.join(pages[0].split())
    for pdf in [PUB/'manuscript.pdf',PUB/'slides/tutorial.pdf']:
        doc=ET.fromstring(subprocess.check_output(['pdftotext','-bbox',pdf,'-']))
        for page in doc.findall('.//{*}page'):
            words=page.findall('.//{*}word')
            assert len(words)>5, 'Blank publication page'
            for w in words:
                assert -1<=float(w.attrib['xMin'])<float(w.attrib['xMax'])<=float(page.attrib['width'])+1
                assert -1<=float(w.attrib['yMin'])<float(w.attrib['yMax'])<=float(page.attrib['height'])+1
    checks['every_page_has_text_inside_bounds']=True
    assert (BASE/'slides/tutorial.pdf').read_bytes()==(PUB/'slides/tutorial.pdf').read_bytes()
    checks['official_kit_unchanged']=True
    suite=BASE/'artifacts/draft04/publication/final_tests.log'
    if suite.is_file():
        final_line=suite.read_text().strip().splitlines()[-1]
        match=re.fullmatch(r'(\d+) passed in ([0-9.]+)s(?: \([^)]*\))?',final_line)
        assert match, final_line
        checks['experiment_tests']={'passed':int(match[1]),'seconds':float(match[2]),'log_sha256':hashlib.sha256(suite.read_bytes()).hexdigest(),
                                    'command':'OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m pytest -c pyproject.toml tests -q'}

    data=pd.read_csv(EV/'historical/sequence_membership.csv')
    d=read(EV/'historical/sequence_counts.json')
    for kind,count in d['counts'].items():
        score=pd.read_csv(EV/'historical/video_scores.csv')
        if kind=='normal':score=score[score.binary_label.eq(0)]
        if kind=='focal':score=score[score.focal_eligible]
        v=data[data.source_id.isin(score.source_id)]
        assert len(v)==count['sequences'] and v.windows.sum()==count['windows']
    checks['historical_sequence_counts_verified']=True
    refits=[read(p) for p in (EV/'prediction/full/refits').glob('*.json')]
    assert {(v['seed'],v['fold']) for v in refits}=={(s,f) for s in (42,1042) for f in range(4)}
    assert all(max(v['maximum_absolute_difference'].values())==0 for v in refits)
    checks['fresh_ridge_refits_matching_exactly']=sum(len(v['policies']) for v in refits)
    record=read(EV/'rendered_pages.json')
    assert record['paper']['sha256']==hashlib.sha256((PUB/'manuscript.pdf').read_bytes()).hexdigest()
    assert record['slides']['sha256']==hashlib.sha256((PUB/'slides/tutorial.pdf').read_bytes()).hexdigest()
    assert not links,links
    (EV/'package_validation.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(checks)
if __name__=='__main__':check()
