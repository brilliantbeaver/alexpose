"""Vector illustrations shared by the GAVD notebooks and their reading guide."""
from io import StringIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from IPython.display import SVG, display

EXP = Path(__file__).resolve().parents[1]
LABELS = ["normal", "parkinsons", "stroke", "cerebral palsy", "myopathic"]
NAMES = dict(zip(LABELS, ["Normal", "Parkinson’s", "Stroke", "Cerebral palsy", "Myopathic"]))
COLORS = dict(zip(LABELS, ["#008477", "#7452b8", "#be4d16", "#2368ae", "#b03676"]))
INK = "#19304b"
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "svg.fonttype": "none",
                     "svg.hashsalt": "gavd-five", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8b9ba9", "axes.labelcolor": INK, "text.color": INK,
                     "axes.titleweight": "bold", "axes.titlecolor": INK})


def show(fig, name=None):
    stream = StringIO()
    fig.savefig(stream, format="svg", bbox_inches="tight", facecolor="white", metadata={"Date": None})
    plt.close(fig)
    svg = '\n'.join(line.rstrip() for line in stream.getvalue().split('\n'))
    if name:
        path = EXP / "docs" / "gavd5-figures" / f"{name}.svg"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(svg)
    display(SVG(svg))


def flow(stages):
    fig, ax = plt.subplots(figsize=(10.8, 1.65))
    ax.set(xlim=(0, len(stages)), ylim=(0, 1))
    ax.axis("off")
    for i, (title, detail) in enumerate(stages):
        tone = list(COLORS.values())[i % len(COLORS)]
        ax.add_patch(FancyBboxPatch((i+.035, .12), .85, .76, boxstyle="round,pad=.018,rounding_size=.05",
                                    linewidth=1.6, edgecolor=tone, facecolor="#f6f8fb"))
        ax.text(i+.46, .66, title, ha="center", color=tone, weight="bold", fontsize=12)
        ax.text(i+.46, .37, detail, ha="center", va="center", fontsize=9.5)
        if i+1 < len(stages):
            ax.annotate("", (i+1.027,.50), (i+.90,.50), arrowprops=dict(arrowstyle="->", color=INK, lw=1.8))
    return fig


def split_diagram():
    fig, ax = plt.subplots(figsize=(8, 3))
    for row in range(5):
        for col in range(5):
            test = row == col
            ax.add_patch(plt.Rectangle((col, row), 1, 1, ec="white", lw=2,
                                       fc="#7a3f9b" if test else "#caeae7"))
            ax.text(col+.5, row+.5, "Test" if test else "Train", ha="center", va="center",
                    color="white" if test else INK, weight="bold" if test else "normal")
    ax.set(xlim=(0,5), ylim=(5,0), xticks=np.arange(5)+.5, yticks=np.arange(5)+.5,
           xticklabels=[f"Group {i}" for i in range(1,6)], yticklabels=[f"Round {i}" for i in range(1,6)])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return fig


EDGES = [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),
         (23,25),(25,27),(27,29),(29,31),(24,26),(26,28),(28,30),(30,32)]


def stick(ax, xy, valid, color):
    for a, b in EDGES:
        if valid[a] and valid[b]:
            ax.plot(xy[[a,b],0], xy[[a,b],1], c=color, lw=2)
    ax.scatter(xy[valid,0], xy[valid,1], s=10, c=color)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")


def teacher_student():
    fig, ax = plt.subplots(figsize=(10,3))
    ax.set(xlim=(0,10),ylim=(0,3))
    ax.axis("off")
    def box(x,y,w,text,color):
        ax.add_patch(FancyBboxPatch((x,y),w,.64,boxstyle="round,pad=.035,rounding_size=.1",
                                    fc="#f6f8fb",ec=color,lw=1.6))
        ax.text(x+w/2,y+.32,text,ha="center",va="center",weight="bold",color=color,fontsize=10)
    def arrow(start,end):
        ax.annotate("",end,start,arrowprops=dict(arrowstyle="->",color=INK,lw=1.6))
    box(.1,1.84,1.9,"Augmented view",COLORS["normal"])
    box(2.5,1.84,2,"Masked student",COLORS["normal"])
    box(5.05,1.84,1.75,"Predictor",COLORS["normal"])
    box(.1,.36,1.9,"Original input",COLORS["parkinsons"])
    box(2.5,.36,2,"Teacher",COLORS["parkinsons"])
    box(5.05,.36,1.75,"Target features",COLORS["parkinsons"])
    box(7.55,1.1,2.22,"Hidden-feature loss",COLORS["stroke"])
    for y in (2.16,.68):
        arrow((2.06,y),(2.44,y))
        arrow((4.56,y),(4.99,y))
        arrow((6.86,y),(7.49,1.42))
    arrow((3.50,1.78),(3.50,1.05))
    ax.text(3.68,1.41,"Weight average",ha="left",va="center",fontsize=9)
    return fig
