"""Fingerprint reader artifacts, their producers and the scoped study environment."""
import argparse
import hashlib
import importlib.metadata as packages
import json
import platform
from pathlib import Path
from draft04_publication import BASE, PUB, EV


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_revision():
    environment=dict(python=platform.python_version(),system=platform.system(),architecture=platform.machine(),
                     distributions={d.metadata['Name']:d.version for d in sorted(packages.distributions(),key=lambda x:x.metadata['Name'].lower())})
    (EV/'environment.json').write_text(json.dumps(environment,indent=2)+'\n')
    files=set()
    for parent,pattern in [(PUB,'**/*'),(BASE/'scripts','draft04_*.py'),(BASE/'scripts/draft04_sources','**/*'),
                           (BASE/'aaai_gait','draft04_*.py'),(BASE/'tests','test_draft04*.py')]:
        for p in parent.glob(pattern):
            if not p.is_file() or '__pycache__' in p.parts or p.name in ('revision.json',):continue
            if EV/'review' in p.parents: continue
            files.add(p)
    for p in [BASE/'README.md',*(BASE/'slides'/s for s in ('README.md','index.html','tutorial.pdf','tutorial.md'))]:
        files.add(p)
    hashes={str(p.relative_to(BASE)):digest(p) for p in sorted(files)}
    revision=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    (EV/'revision.json').write_text(json.dumps(dict(revision=revision,scope='Authored code and reader outputs; independent review reports are attached separately.',sha256=hashes),indent=2)+'\n')
    print(revision)


if __name__=='__main__':
    write_revision()
