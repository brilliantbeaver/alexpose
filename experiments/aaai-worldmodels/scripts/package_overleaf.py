"""Build uploadable Med-WM projects from the published LaTeX sources."""

from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

DOCS = Path(__file__).resolve().parents[1] / 'docs'


def package(draft, output):
    source = draft / 'manuscript.tex'
    figures = re.findall(r'\\includegraphics\[[^\]]*\]\{([^}]+)\}', source.read_text())
    inputs = ['aaai2027.sty', 'aaai2027.bst', 'references.bib', *dict.fromkeys(figures)]
    with TemporaryDirectory(dir=output.parent) as temp:
        archive = Path(temp) / output.name
        with ZipFile(archive, 'w') as project:
            for path in [source, *(draft / name for name in inputs)]:
                name = 'main.tex' if path == source else path.relative_to(draft).as_posix()
                member = ZipInfo(name, date_time=(2026, 11, 20, 0, 0, 0))
                member.compress_type = ZIP_DEFLATED
                member.external_attr = 0o100644 << 16
                project.writestr(member, path.read_bytes())
        archive.replace(output)


if __name__ == '__main__':
    output_dir = DOCS / 'overleaf'
    output_dir.mkdir(exist_ok=True)
    for draft_name in ('draft01', 'draft02', 'draft03'):
        package(DOCS / draft_name, output_dir / f'medwm-{draft_name}.zip')
