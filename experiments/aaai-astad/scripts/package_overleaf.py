"""Build and test private ASTAD author projects and their anonymous review PDFs.

Requires pdfLaTeX, BibTeX, Poppler and rsvg-convert on PATH.
The experiment's archived, evidence-linked manuscript editions are the inputs.
"""
from pathlib import Path
import math
import re
import shutil
import subprocess
import tempfile
import zipfile
import xml.etree.ElementTree as ET


DOCS = Path(__file__).resolve().parents[1] / "docs"
KIT = DOCS / "draft01" / "author_kit"
OUTPUT = DOCS / "overleaf"
REVIEW = r"\usepackage[submission]{aaai2027}"
NAMED = r"\usepackage{aaai2027}"
OLD_BYLINE = "\n".join([r"\author{Anonymous Authors}", r"\affiliations{Anonymous Institution}"])
BYLINE = r"""\author{
    Alexander Mui\textsuperscript{\rm 1},
    Theodore Mui\textsuperscript{\rm 2},
    Phil Mui\textsuperscript{\rm 3}
}
\affiliations{
    \textsuperscript{\rm 1}Aspiring Scholars Directed Research Program\\
    \textsuperscript{\rm 2}Stanford University\\
    \textsuperscript{\rm 3}Salesforce AI Research
}"""
IDENTITIES = ("Alexander Mui", "Theodore Mui", "Phil Mui",
              "Aspiring Scholars Directed Research Program", "Stanford University",
              "Salesforce AI Research")
OBSOLETE = "AlexPose Research Team"


def output_of(args, directory):
    result = subprocess.run(args, cwd=directory, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        raise RuntimeError(f"{args[0]} failed in {directory.name}\n{result.stdout[-3500:]}")
    return result.stdout


def print_figure(svg, width_pt, work):
    """Keep editable SVG geometry and size labels at their final printed width."""
    tree = ET.parse(svg)
    root = tree.getroot()
    labels = root.findall(".//{*}text")
    legend = root.find(".//*[@id='legend_1']")
    if svg.stem == "detection_difference":
        # The caption identifies the matching variables.
        next(t for t in labels if t.text == "Age/sex matched").text = "Matched pairs"
    if svg.parent.parent.name == "draft03" and svg.stem == "failure_cases":
        legend.set("transform", "translate(0 8)")
    if svg.parent.parent.name == "draft03" and svg.stem == "timing_limits":
        label = next(t for t in labels if t.text == "Own-leg error minus both-leg error")
        label.set("transform", "translate(4 0) " + label.get("transform"))
    if svg.stem == "paired_masks":
        # Increase row separation without stretching glyphs or changing cell membership.
        box = root.get("viewBox").split()
        box[3] = str(float(box[3]) * 1.34)
        root.set("viewBox", " ".join(box))
        root.set("height", box[3] + "pt")
        root.find(".//*[@id='figure_1']").set("transform", "scale(1 1.34)")
        for label in labels:
            y = float(label.attrib["y"])
            label.set("transform", f"translate(0 {y}) scale(1 {1 / 1.34}) translate(0 {-y})")
    if svg.stem == "angle_example":
        # Move the three legend entries below the curve for single-column printing.
        root.set("viewBox", "0 0 475.2 285")
        root.set("height", "285pt")
        for index in range(3):
            handle, text_group = list(legend)[2 * index:2 * index + 2]
            y = float(text_group.find(".//{*}text").get("y"))
            transform = f"translate(-214 {226 + index * 23 - y})"
            handle.set("transform", transform)
            text_group.set("transform", transform)
        ylabel = next(t for t in labels if t.text == "Left knee flexion (degrees)")
        ylabel.text = "Left knee flexion (°)"
        ylabel.set("transform", "translate(-6 0) " + ylabel.get("transform"))
        xlabel = next(t for t in labels if t.text == "Time from window start (seconds)")
        xlabel.set("transform", "translate(0 8) " + xlabel.get("transform"))
    view_width = float(root.attrib["viewBox"].split()[2])
    min_size = math.ceil(100 * 9.1 * view_width / width_pt) / 100
    for label in labels + root.findall(".//{*}tspan"):
        style = label.get("style", "")
        style = re.sub(r"font-size:\s*([\d.]+)px",
                       lambda m: f"font-size: {max(float(m[1]), min_size):g}px", style)
        label.set("style", re.sub(r"font-family:[^;]+", "font-family: Helvetica, Arial, sans-serif", style))
    tree.write(work / "lettering.svg", encoding="utf-8", xml_declaration=True)
    output_of(["rsvg-convert", "-f", "pdf", "-o", "lettering.pdf", "lettering.svg"], work)
    output_of(["pdftocairo", "-svg", "lettering.pdf", "outlines.svg"], work)
    output_of(["rsvg-convert", "-f", "pdf", "-o", "outlines.pdf", "outlines.svg"], work)
    return (work / "outlines.pdf").read_bytes()


def make_project(draft, archive):
    source = (draft / "manuscript.tex").read_text()
    if source.count(OLD_BYLINE) != 1 or source.count(REVIEW) != 1:
        raise ValueError(f"Check the current author block in {draft.name}")
    source = source.replace(OLD_BYLINE, BYLINE)
    source = source.replace(REVIEW, "% Private named preview: remove [submission] on the next line.\n" + REVIEW)
    if OBSOLETE.casefold() in source.casefold():
        raise ValueError(f"Obsolete credit in {draft.name}")
    if draft.name == "draft04":
        source = source.replace(r"width=0.91\textwidth", r"width=\textwidth")
        # Queue the wide loss and ranking panels before the corresponding results
        # paragraphs so the two-column compositor can place them alongside the text.
        for figure, before in (("paired_losses", r"\section{Results}"),
                               ("ranking_effects", r"\subsection{Does filling the gap improve ranking?}")):
            blocks = re.findall(r"\\begin\{figure\*\}.*?\\end\{figure\*\}", source, re.S)
            block = next(b for b in blocks if f"figures/{figure}.pdf" in b)
            source = source.replace(block, "").replace(before, block + "\n\n" + before)
    figures = re.findall(r"\\includegraphics\[width=([\d.]*)\\(textwidth|columnwidth)\]"
                         r"\{(figures/[\w.-]+\.pdf)\}", source)
    if not figures or len(figures) != source.count(r"\includegraphics"):
        raise ValueError(f"Unresolved figure path in {draft.name}")
    files = {"main.tex": source.encode(), "references.bib": (draft / "references.bib").read_bytes()}
    for name in ("aaai2027.sty", "aaai2027.bst"):
        files[name] = (draft / name).read_bytes()
        if files[name] != (KIT / name).read_bytes():
            raise ValueError(f"{draft.name}/{name} differs from the author kit")
    for factor, unit, name in figures:
        width = float(factor or 1) * (504 if unit == "textwidth" else 238.5)
        files[name] = print_figure((draft / name).with_suffix(".svg"), width, archive.parent)
    with zipfile.ZipFile(archive, "w") as project:
        for name, contents in sorted(files.items()):
            entry = zipfile.ZipInfo(name)
            entry.external_attr = 0o100644 << 16
            project.writestr(entry, contents, compress_type=zipfile.ZIP_DEFLATED)


def compile_pdf(directory):
    pdftex = ["pdflatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode", "main.tex"]
    output_of(pdftex, directory)
    output_of(["bibtex", "main"], directory)
    for _ in range(5):
        output_of(pdftex, directory)
        log = (directory / "main.log").read_text(errors="replace")
        if "Rerun" not in log and "undefined" not in log:
            break
    warnings = re.findall(r"^.*(?:undefined|multiply defined|Overfull \\[hv]box|Rerun to get).*?$",
                          log, flags=re.MULTILINE | re.IGNORECASE)
    if warnings:
        raise ValueError("\n".join(warnings))
    return directory / "main.pdf"


def check_pdf(directory, review):
    pages = output_of(["pdftotext", "main.pdf", "-"], directory).rstrip("\f").split("\f")
    info = output_of(["pdfinfo", "-custom", "main.pdf"], directory)
    fonts = output_of(["pdffonts", "main.pdf"], directory).splitlines()[2:]
    if not fonts or any("Type 3" in row or "CID" in row or "Identity-H" in row
                        or row.split()[-5] != "yes" for row in fonts):
        raise ValueError("Unexpected PDF fonts")
    dimensions = output_of(["pdfinfo", "-f", "1", "-l", str(len(pages)), "main.pdf"], directory)
    if len(re.findall(r"size:\s+612 x 792 pts \(letter\)", dimensions)) != len(pages):
        raise ValueError("Wrong paper size")
    # The kit flushes floats before the bibliography. These manuscripts all
    # enter References on or before page 7, so any subsequent pages are references.
    starts = [i for i, page in enumerate(pages, 1) if re.search(r"^References$", page, re.M)]
    if len(starts) != 1 or starts[0] > 7 or len(pages) > 9:
        raise ValueError(f"Review pagination manually: {len(pages)} pages, References on {starts}")
    text = " ".join((" ".join(pages) + " " + info).split()).casefold()
    if any(term in text for term in (OBSOLETE.casefold(), "alexpose", "/users/", "pmui")):
        raise ValueError("Identifying project text in PDF")
    first = " ".join(pages[0].split()).casefold()
    if review:
        if "anonymous submission" not in first or any(v.casefold() in text for v in IDENTITIES):
            raise ValueError("Review PDF failed the anonymity check")
    elif "anonymous submission" in first or any(v.casefold() not in first for v in IDENTITIES):
        raise ValueError("Named PDF failed the author/affiliation check")
    return len(pages), starts[0]


def build(draft):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        archive = root / f"{draft.name}-overleaf.zip"
        make_project(draft, archive)
        for mode in ("review", "named"):
            work = root / mode
            with zipfile.ZipFile(archive) as project:
                project.extractall(work)
            if mode == "named":
                main = work / "main.tex"
                main.write_text(main.read_text().replace(REVIEW, NAMED))
            compile_pdf(work)
            count, references = check_pdf(work, review=mode == "review")
            print(f"{draft.name} {mode}: {count} pages, References on page {references}")
        OUTPUT.mkdir(exist_ok=True)
        shutil.copyfile(archive, OUTPUT / archive.name)
        shutil.copyfile(root / "review/main.pdf", OUTPUT / f"{draft.name}-review.pdf")


if __name__ == "__main__":
    for number in range(1, 5):
        build(DOCS / f"draft{number:02}")
