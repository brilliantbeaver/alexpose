# Gait forecasting across walking conditions

**The recommended submission is the three-page short empirical paper.** It tests whether the recent past tells a model how far to move its next pose. The six-page full paper adds the signed-motion experiment, coverage and camera sensitivities, and a separate external operating-point study. Both use the AAAI 2027 two-column format. Each Overleaf archive contains a root-level main.tex, the AAAI style and bibliography style, the cited references, and the required figures. Select pdfLaTeX when importing a ZIP.

| Material | Files |
| --- | --- |
| Short paper | [PDF](draft-short/main.pdf), [Overleaf ZIP](draft-short/overleaf.zip), [short-paper notes](draft-short/README.md) |
| Full paper | [PDF](manuscript.pdf), [Overleaf ZIP](medwm-draft04-overleaf.zip), [editable source](manuscript.tex), [reading copy](manuscript.md) |
| Submission fields | [Keywords and track rationale](submission.md) |
| Illustrated tutorial | [Browser slides](../../slides/draft04.html) and [vector PDF](../../slides/draft04.pdf) |
| Reviewer materials | [Draft-by-draft scores](draft_assessment.md), [review findings and repairs](review.md), [PDF and bundle checks](build_record.json), [execution record](run_record.json) |

## What the experiment found

A normal-trained posture model proposed a displacement for each knee, ankle, heel and forefoot. In a follow-up forecast using eight observed samples as the immediate history, taking half that displacement reduced mean squared error by 15.6% relative to holding the last pose across 202 recording groups in seven further GAVD contexts. It improved on persistence in 146 groups. Estimating a weight from the previous eight-sample forecast brought no clear additional gain. The fixed half also improved on both endpoint forecasts after excluding exercise. Across the four focal clinical annotations its gain over persistence had a wide interval spanning zero. The fixed half was chosen before evaluating the mixtures, after earlier experiments on this corpus had already motivated shrinkage. [Paired results](../../artifacts/draft04_adaptive/adaptive_half_contrasts.csv)

The longer, sixteen-sample-origin posture experiment answers a related question. The full transition improved normal-group error by 46%. Its loss across seven additional contexts was driven by exercise. Excluding exercise reversed the comparison and gave a gain of 0.00886 squared torso lengths over persistence in 112 groups. The two origin lengths have different fits and target-support requirements. Compare methods within their own experiment. [Exercise sensitivity](../../artifacts/draft04_coverage/exercise_transport_sensitivity.csv)

## What GAVD can establish

We inventoried all 1,874 sequences and 348 uploads across the 12 annotation folders. The native pose release supplied 1,601 reviewed sequences. Timing, joint support and disjoint-frame requirements retained **1,376 sequences, 315 uploads, 275 related recording groups, and 4,458 windows**. In the five requested categories there were 469 eligible sequences and 78 related groups. All 291 catalogue sequences annotated normal were considered. Only 180 sequences from 27 uploads and 26 related groups met the final criteria. No new video downloads were required. Original media stay under data/videos-gavd and the reviewed retrieval workflow stores newly recovered files by source ID. [Cohort, ingestion and attrition](cohort.md)

These data support a test across heterogeneous public recordings. They do not establish patient-disjoint, site-disjoint, longitudinal, diagnostic, or intervention generalizability. Related groups can still contain different people, and the same person can appear in unlinked uploads. GAVD lacks the clinical and acquisition information needed to explain whether a forecast changes because of disease, camera direction, task, assistance, or recording selection. The 90-participant external evidence concerns earlier full-frame movement scores. It does not test the newer boxed-pose model. Prospective validation requires an independently collected population and a fixed acquisition and analysis protocol.

## Notebooks and replay

Use Python 3.12 and the dependencies in the [experiment project](../../pyproject.toml). The three modelling tutorials read the same measured coordinate arrays, visibility masks, measured times, and recording-group assignments. The data tutorial additionally checks the raw pose release and reruns Ambient on an original video. Notebook 28 needs the local media, model, and native-pose caches listed in the cohort report. The forecast notebooks can refit from the prepared panel. The threshold analysis runs from published score tables alone.

| Notebook | What it checks |
| --- | --- |
| [27. Motion direction](../../27_motion_direction_forecasting.ipynb) | It refits a direction-sensitive model and a magnitude control, then tests the effect of reversing signed slopes. |
| [28. GAVD coverage and transport](../../28_gavd_coverage_and_transport.ipynb) | It traces the annotations to real native frames, rebuilds the cohort and explains the effect of views, overlapping labels, and exercise. |
| [29. Adaptive posture forecasting](../../29_adaptive_posture_forecasting.ipynb) | It reproduces the half-step and fitted weights on the same futures, with recording-group uncertainty. |
| [30. A threshold in a new population](../../30_threshold_transport.ipynb) | It recomputes external flag counts, ranks and grouped-cutoff sensitivity from the archived score tables. |

From the experiment directory, the following commands use the Python 3.12 environment that ran the modelling analyses on this machine. Another installation can substitute its own study interpreter.

```bash
../aaai-astad/.venv/bin/python scripts/run_draft04_direction.py
../aaai-astad/.venv/bin/python scripts/run_draft04_adaptive.py
../aaai-astad/.venv/bin/python scripts/draft04_adaptive_half_contrasts.py
../aaai-astad/.venv/bin/python scripts/draft04_threshold.py
../aaai-astad/.venv/bin/python scripts/build_draft04_paper.py
```

The full-paper build requires pdfLaTeX with the official style's newtx fonts, BibTeX, Poppler, Pandoc, Matplotlib and librsvg (rsvg-convert). It builds figures from the recorded estimates, creates the Overleaf archive, extracts that archive into an empty directory, and compiles the delivered PDF there. The [build receipt](build_record.json) records the hashes of the source and final files. The earlier drafts and their frozen run identities remain available for comparison.
