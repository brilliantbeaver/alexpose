# Limits of Cross-Leg Reconstruction for Gait Anomaly Detection

A missing ankle trajectory raises two questions. Can a predictor recover the coordinates, and does the recovered movement help a detector rank an entire recording? This package follows the same missing segment through both comparisons.

[Anonymous workshop paper (PDF)](manuscript.pdf) · [Editable manuscript](manuscript.md) · [LaTeX source](manuscript.tex) · [Slide tutorial](slides/index.html) · [Slide PDF](slides/tutorial.pdf) · [Protocol](protocol.md) · [Evidence index](evidence/README.md)

Across 135 normal gait sequences from 28 recordings, the historical both-leg model trained with random hiding reduced grouped-gap mean squared error by **19.5%** relative to the own-leg correction. Training the same both-leg predictor on anatomical gaps reduced its error by a further **7.7%** (post hoc 95% interval, 6.4% to 9.0%, conditional on fixed fits). The scattered-gap gain was uncertain. Separately, 109 of 128 healthy laboratory participants had lower angle error with both-leg prediction.

Of 578 gait sequences from the normal and four condition groups, 566 supplied measurable movement in all eight gap scenarios. Across 94 recording scores, both-leg repair changed the area under the receiver operating characteristic curve (AUROC) from 0.532 to 0.503 (paired difference −0.029, 95% interval −0.133 to 0.057). In the new laboratory test, both-leg repair and visible scoring reached 0.949 and 0.955 AUROC on 178 participants. Their paired difference was −0.006 (95% interval, −0.029 to 0.016). In the earlier experiment, adding a cross-leg score to a movement score gave AUROCs of 0.576 versus 0.694 on 90 focal recordings and 0.892 versus 0.958 in the laboratory. All 24 earlier outer timing checks failed prediction adequacy on their paired inputs.

## What this population can answer

The Gait Abnormality in Video Dataset (GAVD) supports a **recording-level comparison across web videos**. The full catalog has 348 uploads and 1,874 annotated sequences in 12 folders. A person can appear in many windows, sequences or uploads. Labels come from the dataset folders and lack independent clinical adjudication. The normal, parkinsons, stroke, cerebral palsy and myopathic folders supply 103 focal uploads and 666 sequences. Each upload counts once per binary endpoint, including stroke. The broad endpoint keeps the same scoring rule and includes every non-normal folder. The earlier eligible focal cohort contained 457 gait sequences from 90 recordings, including 135 sequences from 28 normal recordings. Of the 457 sequences, 449 came from the focal folders. The other eight came from the generic abnormal folder of a recording also annotated for cerebral palsy. The recording counts once. The full eligible prediction cohort contained 1,381 sequences. [Sequence counts and membership](evidence/historical/sequence_counts.json)

We extracted the annotated frames for all 1,686 candidate sequences from 330 uploads. Alignment, pose and clock checks retained 1,601 sequences from 321 uploads. Of their 5,892 scheduled windows, 5,807 had a measured joint position after normalization. The detector additionally requires observable movement on the challenged side in all eight scenarios. The sequence and recording totals for that last step are in the results above. [All 12 folders](evidence/cohort/folders.csv) · [Sequence-by-sequence attrition](evidence/cohort/full_attrition.csv) · [Recording scores and support](evidence/recording_summary.md)

All 28 previously eligible normal uploads informed development. Group repeat footage, overlapping intervals and known participants before splitting. The [role ledger](evidence/detection/final_catalog_roles.csv) and [reviewed links between recordings](evidence/cohort/full_related_recordings.csv) record the groups used here. Unknown links may remain. Check the [media and sequence ledgers](evidence/cohort/) for decoding, time range, person alignment, camera view, assistance, quarantine and inclusion. Multiple windows contribute evidence about a recording without increasing the number of people evaluated.

Generalization to patients at new clinics needs independent participant data. The separately fitted laboratory test includes healthy adults and stroke survivors only. It uses sagittal hip, knee and ankle angles in degrees. Walking speed can influence their distributions. [Laboratory publication](https://www.nature.com/articles/s41597-023-02767-y)

## Follow the experiment

| Notebook with saved outputs | What to inspect |
| --- | --- |
| [18. Cohort and observations](notebooks/18_cohort_and_observations.ipynb) | Follow a real annotation through decoder indexing, person-box scaling, pose extraction, pixel restoration and a valid four-sample token. |
| [19. Training masks and controls](notebooks/19_training_masks_and_controls.ipynb) | Compare finished mask grids on one window. Follow the ankle and forefoot exchange and see which hidden values have measured answers. |
| [20. Predicting the hidden segment](notebooks/20_predicting_the_hidden_segment.ipynb) | Replay the archived source comparisons and inspect paired losses from the new normal-only fits. |
| [21. Detecting unusual movement](notebooks/21_detecting_unusual_movement.ipynb) | Trace a window through hiding, repair and movement distance. Inspect paired differences, exclusions, per-folder scores and failure cases. |
| [22. Replication and manuscript evidence](notebooks/22_replication_and_manuscript_evidence.ipynb) | Reopen a raw angle trial, apply the fitted models to every held-out participant, rebuild the rankings and check the publication tables. |

The earlier authored notebooks 00–17 have no saved outputs in this checkout. Notebooks 00–07 concern supervised models and forecasting, 08–11 the 251-recording context experiment, and 12–17 the 304-recording prediction experiment. Historical execution records describe runs performed in a prepared workspace. They do not certify new executions on this checkout. [Execution record](../current_execution_validation.md) · [Context results](../context_study_results.md) · [Prediction results](../iteration02/results.md) · [Paired completion audit](../draft03/advisory/completion_audit_v1/README.md)

## Reproduce the results

From the repository root, prepare the experiment interpreter and change to the study directory.

```bash
uv sync --project experiments/aaai-astad --extra external --python 3.12
cd experiments/aaai-astad
```

The [cohort ledger](evidence/cohort/) identifies the annotation and media fingerprints. Fresh GAVD extraction needs the original videos under `data/videos-gavd/`, the tracked annotations and the declared BlazePose model. The [prediction record](evidence/prediction/README.md) and [recording detector record](evidence/detection/README.md) give the producer commands, input roles and run identities. Media, raw poses, clocks, predictions and fitted checkpoints live in the ignored `artifacts/draft04/` tree. Historical role reconstruction also uses a fingerprinted export of the frozen registry. Tracked source rows and the executed notebooks remain readable without that archive.

For the laboratory study, download the two named Plug-in Gait archives into the ignored input directory and run the following commands. The published demographic matching IDs are included. Preparation checks file sizes and checksums before extracting a trial. CPU inference and regression use the study's Python 3.12 environment.

```bash
mkdir -p artifacts/draft04/laboratory/input
curl -fL 'https://ndownloader.figshare.com/files/42450060?draft04=full' -o artifacts/draft04/laboratory/input/healthy.zip
curl -fL 'https://ndownloader.figshare.com/files/42450069?draft04=full' -o artifacts/draft04/laboratory/input/stroke.zip
.venv/bin/python scripts/draft04_lab_prepare.py
.venv/bin/python scripts/draft04_lab_run.py --seed 42
.venv/bin/python scripts/draft04_lab_run.py --seed 73
```

Once the recording and participant producers have run, rebuild the publication from the experiment directory. The paper uses Pandoc, pdfLaTeX, BibTeX and the unmodified official AAAI-27 style and bibliography files. A BasicTeX installation needs the font and style packages used by that kit. The build respects `AAAI_TEXMF_HOME`, `AAAI_TEXMF_VAR` and `AAAI_TEXMF_CONFIG` when an installation uses a local TeX tree.

```bash
.venv/bin/python scripts/draft04_visuals.py
.venv/bin/python scripts/draft04_paper.py
.venv/bin/python scripts/draft04_reader.py
.venv/bin/python scripts/draft04_notebooks.py 18 19 20 21 22
.venv/bin/python scripts/draft04_render.py
.venv/bin/python scripts/draft04_evidence.py
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m pytest -c pyproject.toml tests -q > artifacts/draft04/publication/final_tests.log
.venv/bin/python scripts/draft04_validate.py
.venv/bin/python scripts/draft04_evidence.py
```

The notebook runner starts a fresh kernel for each notebook and saves the executed cells. [Kernel execution records](evidence/notebook_execution.json) · [Workshop submission requirements](https://ismart.ece.mcgill.ca/astad4/)
