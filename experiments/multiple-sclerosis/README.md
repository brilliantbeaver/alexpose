# Learning gait patterns from five GAVD conditions

[Start with the illustrated high-school tutorial](docs/GAVD-five-condition-tutorial.md) or open the first notebook below. The question is whether a model can recognize the dataset label of a walk from an unfamiliar video. Each of the seven notebooks contains code, explanations and saved results. The folder name and notebook filenames are retained for existing links. The five current labels are normal, Parkinson’s, stroke, cerebral palsy and myopathic.

| Notebook | What you can inspect |
| --- | --- |
| [00 · Find the walks](00_overview_and_video_gallery.ipynb) | Account for every CSV, trace a box through a source video and assign sources to folds. |
| [01 · Measure the intended person](01_pose_extraction_from_raw_video.ipynb) | Follow a frame number, check the subject box and see five real skeletons. |
| [02 · Build tokens](02_anatomical_mask_and_tokenization.ipynb) | Compare decoded times with the 16-position grid and see two draws of a limb mask. |
| [03 · Learn from normal walks](03_sjepa_model_and_pretrain_normal.ipynb) | Train five fresh models and inspect a mask recorded during training. |
| [04 · Adapt across conditions](04_progressive_finetune_ms_pd_vicreg.ipynb) | Inspect hidden-feature and VICReg loss terms and measure how much the representations vary. |
| [05 · Read a map of walks](05_representation_visualization.ipynb) | Fit a projection on one round’s training examples and place its held-out walks on the same axes. |
| [06 · Compare the predictions](06_capstone_rf_vs_sjepa.ipynb) | Read class errors, source-balanced scores, paired intervals and two repeat splits. |

## What was measured

The complete five-folder census contains 666 sequences from 103 YouTube sources. Of these, 656 had complete verified clips, 652 passed the media review, 641 remained after two further source identity exclusions, and 559 sequences from 93 sources met the pose-quality requirement. A source video can contribute several walks. All of its walks stay together during each of five test rounds. The data tables preserve every excluded sequence and the reason. [Frame provenance](../../data/gavd/README.md) · [Media audit](../../data/videos-gavd/README.md) · [Cohort ledger](artifacts/gavd5/cohort.csv) · [Pose ledger](artifacts/gavd5/poses_index.csv)

The primary score averages sequence recall within each source, then across sources within a label, then across the five labels. The angle-based Random Forest achieved **33.6%** and the adapted S-JEPA classifier achieved **25.4%**. The paired source bootstrap put the forest’s advantage at **8.2 percentage points** with a **95% interval of 0.5 to 15.6 points** for the fitted predictions. The two further fold assignments also favored the forest. All three partitions reuse these recordings. The results address this dataset’s annotation labels and eligible walks. [Primary results](artifacts/gavd5/models/metrics.csv) · [Paired intervals](artifacts/gavd5/models/intervals.csv) · [Repeat splits](artifacts/gavd5/robustness/summary.csv)

## Replay the study

Use Python 3.12 and the experiment lockfile. From the repository root, enter the experiment and run the following commands. The first notebook checks the pinned CSV inventory and source video fingerprints. Notebook 01 verifies the optional archived image detections or extracts them from the local videos. Notebook 03 refits the main models. Notebook 06 refits the two additional partitions. Each notebook runs in a fresh kernel.

```bash
cd experiments/multiple-sclerosis
uv sync --frozen
uv run python scripts/scripts_build_notebooks.py --execute
uv run python scripts/scripts_build_notebooks.py --check
uv run python scripts/gavd5_models.py --verify
uv run python scripts/gavd5_repeat.py --verify
uv run python scripts/gavd5_audit.py
```

For one lesson, append `--only 06` to the build or check command. Running a later notebook in isolation requires the preceding data and model artifacts. You can also select this experiment's Python interpreter as the notebook kernel and run the cells in order. The unexecuted generator mode writes fresh notebooks without outputs. Use `--execute` to publish finished notebooks and regenerate their vector figures.

Raw replay needs the literal GAVD annotation folders, the retained source and clip manifests, local original videos in `data/videos-gavd`, the recorded source identity exclusions, and `data/models/pose_landmarker_lite.task`. Bulk video and pose files stay local. For a new machine, follow the [source preparation workflow](../../data/videos-ms/gavd-sequences/README.md) and check the fingerprints in the ledgers. New YouTube downloads can differ in edition, dimensions or frame rate. The saved notebooks can be read without these local assets. An optional reference cache under `experiments/aaai-worldmodels/artifacts/runs/restart-full10hz-v1/source_poses` stores raw, label-independent measurements. Extraction validates the cache before use. Fifteen freshly decoded frames were also checked against that cache. [Pose provenance](artifacts/gavd5/poses_provenance.json) · [Fresh-frame replay](artifacts/gavd5/poses_spot_replay.json)

To rerun image inference on all requested samples instead of reading raw detection caches, run `uv run python scripts/gavd5_poses.py --from-video` after notebook 00, then run notebooks 02–06. This can yield different observations with a different pose library or decoder. Use `scripts/gavd5_cohort.py --retry-missing` for a new network check of unavailable sources. Newly recovered or changed recordings require a new cohort and model run.

## Relationship to the earlier study

This GAVD run has a new identity and uses its own artifacts under `artifacts/gavd5/`. The earlier three-label results, historical research notes and manuscript snapshots retain their original meaning. For this cohort, a 16-position relative-time input allows short and long sequences to share one shape and both classifiers to see the same sampled times. It gives up information about absolute cadence. We use fixed training budgets, an initial normal-only stage, adaptation across five labels and a source-balanced primary endpoint. These changes and the changed data preclude a direct before-and-after accuracy comparison. [Historical reports](docs/archive) · [Model run record](artifacts/gavd5/models/run.json)
