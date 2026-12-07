"""Build and verify the manuscript PDF and a standalone Overleaf upload."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile

from draft04_figures import contexts, direction, threshold

PROJECT = Path(__file__).resolve().parents[1]
DRAFT = PROJECT / "docs/draft04"
BUNDLE = DRAFT / "medwm-draft04-overleaf.zip"
ENV = {**os.environ, "SOURCE_DATE_EPOCH":"1795219200","FORCE_SOURCE_DATE":"1"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(args, cwd):
    result = subprocess.run(args, cwd=cwd, env=ENV, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError((result.stdout + result.stderr)[-5000:])
    return result.stdout


def compile_pdf(directory):
    latex = ["pdflatex","-halt-on-error","-interaction=nonstopmode","main.tex"]
    command(latex, directory)
    command(["bibtex","main"], directory)
    command(latex, directory)
    command(latex, directory)
    log = (directory/"main.log").read_text()
    for issue in ("Overfull \\hbox", "Overfull \\vbox", "undefined references", "undefined citations"):
        if issue in log:
            raise ValueError(issue + " in manuscript: " + " ".join(s for s in log.splitlines() if issue in s))
    return directory/"main.pdf"


def build():
    direction()
    contexts()
    threshold()
    source = (DRAFT/"manuscript.tex").read_text()
    figures = re.findall(r"\\includegraphics\[[^\]]+\]\{([^}]+)\}",source)
    files = ["aaai2027.sty","aaai2027.bst","references.bib",*dict.fromkeys(figures)]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        package = root/"bundle.zip"
        with zipfile.ZipFile(package,"w") as bundle:
            for filename in ["manuscript.tex", *files]:
                entry = zipfile.ZipInfo("main.tex" if filename == "manuscript.tex" else filename,
                                        date_time=(2026,11,21,0,0,0))
                entry.compress_type=zipfile.ZIP_DEFLATED
                entry.external_attr=0o100644 << 16
                bundle.writestr(entry, (DRAFT/filename).read_bytes())
        clean = root/"upload"
        with zipfile.ZipFile(package) as bundle:
            bundle.extractall(clean)
        pdf = compile_pdf(clean)
        info = command(["pdfinfo",str(pdf)],root)
        pages = int(re.search(r"^Pages:\s+(\d+)", info, re.M)[1])
        text = command(["pdftotext","-raw",str(pdf),"-"],root)
        pagetext = text.split("\f")[:pages]
        refs = next(i+1 for i,p in enumerate(pagetext) if re.search(r"(?m)^\s*References\s*$",p))
        # The first reference may share a page with the final main-text column.
        last_body = next(i+1 for i,p in enumerate(pagetext) if "Acknowledgments" in p)
        fonts = command(["pdffonts",str(pdf)],root)
        if "612 x 792" not in info or pdf.stat().st_size>=50_000_000 or "Type 3" in fonts or "Identity-H" in fonts:
            raise ValueError("PDF size, page geometry or fonts failed verification")
        if not all(re.search(r"\s+yes\s+(?:yes|no)\s+(?:yes|no)\s+\d+\s+\d+\s*$",s) for s in fonts.splitlines()[2:]):
            raise ValueError("Unembedded font")
        if last_body not in (2,3,4,6,7,8):
            raise ValueError(f"Main text ends on page {last_body}, outside both workshop tracks")
        shutil.copyfile(pdf,DRAFT/"manuscript.pdf")
        shutil.copyfile(package,BUNDLE)
        record = {"submission_track":"Full paper" if last_body>=6 else "Short paper",
                  "main_text_ends_page":last_body,"references_start_page":refs,"pdf_pages":pages,
                  "compiled_from_clean_unpacked_zip":True,"embedded_fonts_verified":True,
                  "paper_size":"US Letter","pdf_bytes":pdf.stat().st_size,
                  "compiler":command(["pdflatex","--version"],root).splitlines()[0],
                  "source_sha256":{n:sha(DRAFT/n) for n in ["manuscript.tex",*files]},
                  "pdf_sha256":sha(pdf),"zip_sha256":sha(package)}
        (DRAFT/"build_record.json").write_text(json.dumps(record,indent=2)+"\n")
    # Parse the body without expanding the publisher's layout macros.
    body = source.split(r"\maketitle", 1)[1].split(r"\end{document}", 1)[0]
    title = re.search(r"\\title\{([^}]+)\}", source)[1].replace(r"\\", " ")
    body = body.replace(r"\begin{abstract}", r"\section*{Abstract}").replace(r"\end{abstract}", "")
    with tempfile.TemporaryDirectory() as tmp:
        reader = Path(tmp)/"reader.tex"
        reader.write_text(body)
        md = command(["pandoc",str(reader),"--from=latex","--to=gfm","--wrap=none","--citeproc",
                      "--bibliography=references.bib","--metadata","reference-section-title=References"],DRAFT)
        md = re.sub(r'<embed src="(figures/[^"]+)\.pdf" />', r'<img src="\1.svg" alt="Study results, described in the caption below." />', md)
        (DRAFT/"manuscript.md").write_text("# " + title + "\n\nAlexander Mui, Theodore Mui, and Phil Mui\n\n" + md)
    print(json.dumps(record,indent=2))


if __name__ == "__main__":
    build()
