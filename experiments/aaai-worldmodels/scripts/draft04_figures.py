"""Vector figures from the reviewed, group-level evaluation tables."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "docs/draft04/figures"
BLUE, RED, GREY = "#186281", "#a44632", "#52616a"
plt.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Arial","Liberation Sans","DejaVu Sans"],"font.size":10, "pdf.fonttype":42,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False})


def save(fig, name):
    with tempfile.TemporaryDirectory() as tmp:
        svg = Path(tmp) / (name + ".svg")
        with plt.rc_context({"svg.fonttype":"path","svg.hashsalt":"medwm27"}):
            fig.savefig(svg, bbox_inches="tight", pad_inches=.04, metadata={"Date":None})
        shutil.copyfile(svg, OUT/(name+".svg"))
        subprocess.run(["rsvg-convert","--format","pdf","--output",str(OUT/(name+".pdf")),str(svg)],
                       check=True, env={**os.environ,"SOURCE_DATE_EPOCH":"1795219200"})
    plt.close(fig)


def direction():
    data = pd.read_csv(PROJECT/"artifacts/draft04_forecast/recording_errors.csv")
    z = data.query("label == 'normal' and horizon == 8").pivot(index="group_id",columns="model",values="error")
    fig, ax = plt.subplots(figsize=(3.26,2.00), layout="constrained")
    for j, (arm, color) in enumerate([("unsigned", BLUE), ("reversed", RED)]):
        gain = 1000*(z[arm]-z.directional)
        # Sorted offsets expose values near zero without random jitter.
        ordered = np.sort(gain)
        offsets = np.resize([-.09,.09,0,.17,-.17],len(gain))
        ax.scatter(ordered,j+offsets,s=14,color=color,alpha=.75,linewidth=0)
        ax.scatter(gain.mean(),j,marker="D",s=53,color="black",zorder=4)
    ax.axvline(0,color=GREY,lw=.8)
    ax.set(yticks=[0,1],yticklabels=["Refit","Reverse"],ylim=(-.4,1.4),
           xlabel="Error difference (× 1,000)")
    ax.tick_params(axis="y",length=0)
    save(fig,"direction")


def contexts():
    data = pd.read_csv(PROJECT/"artifacts/draft04_coverage/transport.csv").set_index("panel")
    names = ["normal","four focal conditions","seven other contexts","groups absent from draft03"]
    labels = ["Normal","Four focal","Seven others","New groups"]
    fig, ax = plt.subplots(figsize=(3.26,2.35), layout="constrained")
    for i, (key, label) in enumerate(zip(names,labels)):
        r = data.loc[key]
        x = 1000*r.difference
        ax.errorbar(x, i, xerr=[[x-1000*r.ci_low],[1000*r.ci_high-x]],fmt="o",capsize=3,color=BLUE if i==0 else RED)
    ax.set(yticks=range(4),yticklabels=[f"{l} ({int(data.loc[k,'groups'])})" for l,k in zip(labels,names)],
           xlabel="Error gain (× 1,000)")
    ax.axvline(0,color=GREY,lw=.8)
    ax.invert_yaxis()
    ax.tick_params(axis="y",length=0)
    save(fig,"contexts")


def threshold():
    old = PROJECT/"docs/draft03"
    gavd = pd.read_csv(old/"source_anomaly_scores.csv").query("label == 'normal'")
    ext = pd.read_csv(old/"participant_scores.csv")
    cutoff = pd.read_csv(PROJECT/"docs/draft04/threshold_rates.csv").query("feature == 'prefix_motion'").cutoff.iloc[0]
    fig, ax = plt.subplots(figsize=(3.26,2.85),layout="constrained")
    series = [("GAVD normal",gavd, GREY),("Ext. normal",ext.query("label == 'normal'"), BLUE),
              ("Ext. osteoarthritis",ext.query("label == 'osteoarthritis'"),RED),
              ("Ext. Parkinson’s",ext.query("label == 'parkinsons'"),"#7b5095")]
    for (name,g,color), style in zip(series, ["-", "--", "-.", ":"]):
        x=np.sort(g.prefix_motion)
        ax.step(np.r_[x[0],x],np.r_[0,np.arange(1,len(x)+1)/len(x)],where="post",label=name,color=color,ls=style,lw=1.6)
    ax.axvline(cutoff,color="black",ls=(0,(3,1,1,1)),lw=1.1,label="Cutoff")
    ax.set(xlabel="Prefix movement (torso lengths/s)",ylabel="Cumulative fraction",ylim=(-.03,1.03))
    ax.legend(fontsize=9.5,loc="upper left",bbox_to_anchor=(-.18,-.35),ncol=2,columnspacing=.7,handlelength=1.4,frameon=False)
    save(fig,"threshold")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    direction()
    contexts()
    threshold()
