"""Generate the short paper's vector figure, compile its source and package Overleaf."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
PAPER = PROJECT / "docs/draft04/draft-short"
DATA = PROJECT / "artifacts/draft04_adaptive"
LABELS = ["Seven contexts", "No exercise", "Focal conditions", "Normal"]
PANEL = ["seven other contexts", "six other contexts excluding exercise", "four focal conditions", "normal"]


def figure():
    table = pd.read_csv(DATA / "adaptive_half_contrasts.csv")
    comparisons = pd.read_csv(DATA / "adaptive_results.csv")
    rows = table[table.reference.eq("persistence")].set_index("panel").loc[PANEL]
    update = comparisons[comparisons.reference.eq("half")].set_index("panel").loc[PANEL]
    y = np.arange(len(rows))[::-1]
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":10.2,"pdf.fonttype":42}):
        fig, axes = plt.subplots(1,2,figsize=(7.0, 2.15),sharey=True,
                                 gridspec_kw={"width_ratios":[1.05,1]})
        fig.subplots_adjust(left=.255,right=.98,bottom=.26,top=.79,wspace=.21)
        for ax, df, title, color, bounds, ticks in [
            (axes[0],rows,"A   Fixed half vs. persistence","#235168",(-10,60),[0,20,40,60]),
            (axes[1],update,"B   Adaptive vs. fixed half","#9a4a29",(-10,15),[-10,-5,0,5,10,15])]:
            x = 1000 * df.gain.to_numpy()
            low, high = 1000 * df.lower95.to_numpy(), 1000 * df.upper95.to_numpy()
            ax.axvline(0, color="#505050", linewidth=.8, linestyle="--")
            ax.errorbar(x, y, xerr=np.stack((x-low,high-x)), fmt="o",color=color,
                        ms=4.1, capsize=2, linewidth=1.2)
            ax.set_title(title, fontsize=10.4, loc="left", fontweight="bold")
            ax.set_yticks(y, [f"{l} ({g})" for l,g in zip(LABELS,df.groups)])
            ax.set_xlim(bounds)
            ax.set_xticks(ticks)
            ax.set_xlabel("Error reduction × 1,000", fontsize=10.2)
            ax.tick_params(axis="y", length=0)
            ax.tick_params(axis="x", labelsize=10.2)
            ax.spines[["top","left","right"]].set_visible(False)
            ax.spines["bottom"].set_color("#909090")
            ax.set_ylim(-.48, 3.48)
        # The AAAI author kit disallows Identity-H font encoding. Preserve the
        # point size and vector paths while outlining only the scientific figure.
        with tempfile.TemporaryDirectory(prefix="medwm-short-figure-") as work:
            svg = Path(work) / "comparisons.svg"
            with plt.rc_context({"svg.fonttype": "path"}):
                fig.savefig(svg, format="svg", metadata={"Date": None})
            subprocess.run(["rsvg-convert","-f","pdf","-o",str(PAPER/"comparisons.pdf"),str(svg)],check=True)
        plt.close(fig)


def build():
    files = ["main.tex","references.bib","aaai2027.sty","aaai2027.bst","comparisons.pdf"]
    with tempfile.TemporaryDirectory(prefix="medwm-short-") as d:
        build_dir = Path(d)
        for f in files:
            shutil.copy2(PAPER / f, build_dir / f)
        env = os.environ.copy()
        if Path("/tmp/medwmtex27/tree").is_dir():
            for key,name in [("TEXMFHOME","tree"),("TEXMFVAR","var"),("TEXMFCONFIG","config")]:
                env.setdefault(key, "/tmp/medwmtex27/"+name)
        for cmd in [["pdflatex","-halt-on-error","-interaction=nonstopmode","main.tex"],
                    ["bibtex","main"],["pdflatex","-halt-on-error","-interaction=nonstopmode","main.tex"],
                    ["pdflatex","-halt-on-error","-interaction=nonstopmode","main.tex"]]:
            output = subprocess.run(cmd,cwd=build_dir,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            if output.returncode:
                raise RuntimeError(output.stdout[-3500:])
        log=(build_dir/"main.log").read_text(errors="replace")
        warnings=[line for line in log.splitlines() if "Overfull" in line or "undefined" in line.lower()]
        shutil.copy2(build_dir/"main.pdf",PAPER/"main.pdf")
    with ZipFile(PAPER/"overleaf.zip","w",ZIP_DEFLATED) as z:
        for f in files:
            z.write(PAPER/f,arcname=f)
    digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    (PAPER/"build.json").write_text(json.dumps({"files":{f:digest(PAPER/f) for f in [*files,"main.pdf","overleaf.zip"]},
        "figure_inputs":{f:digest(DATA/f) for f in ["adaptive_half_contrasts.csv","adaptive_results.csv"]},
        "latex_warnings":warnings},indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--figure-only",action="store_true")
    args=parser.parse_args()
    figure()
    if not args.figure_only:
        build()
