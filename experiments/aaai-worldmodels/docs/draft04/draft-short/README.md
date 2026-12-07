# How Much of a Predicted Gait Movement Should We Trust?

This empirical short paper asks whether a gait forecast benefits from adjusting its displacement separately for each observation window. Its central result comes from 202 related recording groups in seven GAVD annotation contexts. A fixed half displacement reduced mean squared forecast error by 15.6% relative to holding the previous pose. The adaptive rule did better than the fixed half in 101 of 202 groups. Its mean gain of −0.38 thousandths of a squared projected torso length had a 95% interval of [−2.25, 1.49]. Removing exercise left 112 groups and a similar result for adaptation. [Paper](main.pdf) · [Overleaf source](overleaf.zip) · [Submission text](submission.md) · [Review scorecard](scorecard.md)

## What the data establish

This study began with all 1,874 annotated sequences in the GAVD catalogue and used 4,457 supported, nonoverlapping forecast windows from 275 related recording groups. It tests transfer between recording contexts within the same public-video collection. The 26 normal groups available for fitting have limited coverage. The archive has no verified participant identities for this comparison, no independent clinical outcomes and no measured interventions. It cannot establish generalization to new patients, diagnosis or treatment response. The full results include all twelve GAVD labels. [Coverage and attrition](../cohort.md) · [All forecast comparisons](../../../artifacts/draft04_adaptive/adaptive_results.csv) · [Fixed-half comparisons](../../../artifacts/draft04_adaptive/adaptive_half_contrasts.csv)

## Files and reproduction

The PDF has three US Letter pages. The scientific text and references both reach page three. Open the ZIP in Overleaf and select `main.tex` with pdfLaTeX as the compiler. It contains the official AAAI style, bibliography style, bibliography, vector figure and complete paper source. The figure is outlined to preserve the printed labels without CID fonts. Edit the plotting script and source data to regenerate it. The manuscript identifies the authors and their affiliations and includes an AI assistance disclosure. [Workshop format and dates](https://med-wm.github.io/aaai27-mwm/)

The executed notebook refits every forecast and checks the recording-level results. The paper uses the eight-sample-origin experiment. Other runs with sixteen-sample origins have different reference errors. The fixed-half comparison intervals were added after inspection, and all intervals condition on the fitted folds. [Executed notebook](../../../29_adaptive_posture_forecasting.ipynb) · [Analysis protocol](../../../artifacts/draft04_adaptive/protocol.md) · [Model and memberships](../../../artifacts/draft04_adaptive/adaptive_manifest.json)

From `experiments/aaai-worldmodels`, the following command regenerates the vector chart from the result tables, compiles the manuscript, builds the ZIP and records output hashes. It requires the project Python packages, pdfLaTeX, BibTeX and rsvg-convert. The local build used the compatible Python 3.12 environment in the adjacent ASTAD project.

```bash
../aaai-astad/.venv/bin/python scripts/draft04_short_build.py
```

[Build script](../../../scripts/draft04_short_build.py) · [Build receipt](build.json) · [Editable LaTeX](main.tex)
