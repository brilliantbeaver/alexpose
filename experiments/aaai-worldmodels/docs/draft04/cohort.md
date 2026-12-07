# GAVD coverage and recording-level transport

We used every condition folder in the complete local GAVD annotation catalog. The folder named “abnormal” is a published annotation in its own right. Exercise, pregnancy, prosthetic walking and stylized walking also retain their original meanings. The five requested folders include normal walking, Parkinson's, stroke, cerebral palsy and myopathic gait. Each source and annotation sequence appears once in the inventory. The full catalog supports a test of how a short forecast behaves across types of online recording. Its participant identities, sites and clinical measurements are insufficient to establish generalization to new patients or clinical settings. [GAVD inventory](../../../../data/gavd/README.md)

## Where the observations came from

We rebuilt the annotation inventory from 1,874 individual CSV files and verified their identities against the audited review tables. These files describe 458,116 annotated frames across 348 uploads. We did not count the five upstream provenance CSVs a second time. The native-pose release had a decodable original for 337 uploads covering 1,820 sequences. Earlier acquisition used the shared Ambient download helper, searched the existing video inventory, and checked the decoded media. The original videos used here all reside under `data/videos-gavd`. Existing flat files are reused, and the retrieval script places new media under `data/videos-gavd/<source-id>/` with a `previews/` subdirectory. The acquisition receipt recorded four successful retrievals in its main retry pass. This study reused the resulting local release. [Retrieval script](../../../aaai-astad/scripts/draft04_cohort_retrieve.py) and [source receipt](../../../aaai-astad/docs/draft04/evidence/cohort/full_receipt.json)

The earlier extraction used GAVD's one-based native frame numbers. For each frame the producer converted the frame number to a zero-based decoder index, scaled the annotated person's box to the decoded image dimensions, added a 5% margin and passed the RGB crop to Ambient's image-based landmark extractor. It added the crop offset to each of the 33 BlazePose estimates, giving image pixel coordinates and a confidence for each joint. The reviewed release includes a five-frame visual check for alignment and cuts, a complete presentation clock and hashes for annotations, media, pose and clock. A sparse visual review can still miss cuts or switches between people. The tutorial reran all 96 frames of one previously selected sequence through Ambient. It reproduced the raw coordinates and confidence exactly on the local machine, including the three frames without a pose. [Pose producer](../../../aaai-astad/aaai_gait/data.py), [Ambient extractor](../../../../ambient/pose/keypoint_extractor.py) and [executed notebook](../../28_gavd_coverage_and_transport.ipynb)

The boxed extraction differs from the full-image extraction used in draft03. We used only raw full-image pixel coordinates and confidence from the new release. We discarded its whole-sequence normalized coordinates, model inputs and earlier window assignments. Each new window samples the nearest actual measured presentation to a nominal 10 Hz grid, requiring a unique frame within 50 ms of every query. A native frame discontinuity or presentation gap over 150 ms starts a new span. We retained both actual times and one-based native frames for all 24 samples. We subtract the hip midpoint at each observed frame and divide by the median valid torso length over the first 16 observations. This uses 16 BlazePose landmarks in the existing worldmodels order. Both halves separately require at least 70% valid joints with confidence at least 0.5. Each distal leg needs at least four observed joint-time targets among the first four future times and eight among all eight future times. A joint also needs an observed prefix anchor to contribute a future target. The scoring gate can select cleaner futures and is evaluated after prediction. [Window code](../../worldmodels/draft04_coverage.py), [normalization](../../worldmodels/pose.py) and [distal support](../../worldmodels/v2_data.py)

Candidates begin every eight grid steps within an annotation span. After quality checks, the scheduler keeps the candidate ending at the earliest native frame, then repeats on candidates beginning strictly after the preceding end. It breaks ties by earlier start and sequence ID. Across all sequences for one upload, the selected windows therefore occupy disjoint native-frame intervals. If two annotated people share source time, this deliberately retains just one of those candidate intervals. It does not preserve every distinct observable walker. Repeated cuts inside a compilation can still show the same event at different native times. We group identical footage, reviewed footage matches and visually identified recording series across uploads through their transitive connections. This grouping also joins some visually similar instructional clips with unverified participant identity. [Relations](../../../aaai-astad/docs/draft04/evidence/cohort/full_related_recordings.csv) and [window membership](../../artifacts/draft04_coverage/windows.csv)

## How many recordings contribute?

| Folder | Annotated sequences | Reviewed poses | Sequences with a retained window | Retained windows | Uploads contributing windows | Related recording groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal | 291 | 229 | 180 | 316 | 27 | 26 |
| Parkinson's | 47 | 43 | 34 | 100 | 10 | 9 |
| Stroke | 76 | 64 | 58 | 399 | 16 | 16 |
| Cerebral palsy | 64 | 56 | 50 | 184 | 10 | 10 |
| Myopathic | 188 | 178 | 147 | 319 | 28 | 19 |
| Five requested folders | 666 | 570 | 469 | 1,318 | 91 | 78 |
| Abnormal | 767 | 657 | 576 | 2,172 | 107 | 93 |
| Antalgic | 35 | 35 | 34 | 74 | 10 | 10 |
| Exercise | 234 | 221 | 197 | 566 | 91 | 90 |
| Inebriated | 23 | 18 | 11 | 30 | 5 | 5 |
| Pregnant | 6 | 6 | 6 | 10 | 2 | 2 |
| Prosthetic | 39 | 35 | 31 | 213 | 8 | 3 |
| Style | 104 | 59 | 52 | 75 | 2 | 2 |
| All folders | 1,874 | 1,601 | 1,376 | 4,458 | 315 | 275 |

Six related recording groups have more than one retained folder label, so grouped row counts do not always add to the totals. Every group with a normal annotation contains only that label in the retained data. Across the entire catalog, the reviewed sequences yielded 13,948 candidate windows. Of these, 12,711 windows from 1,455 sequences passed the quality rules. Removing shared native time retained 4,458 windows from 1,376 sequences. Only 26 groups contribute the normal training and test population. Processing all twelve folders broadened the transfer evaluation, while the full catalog contains just 32 uploads with normal annotations to begin with. [Coverage counts](../../artifacts/draft04_coverage/coverage.csv)

We can account for all 498 omitted sequences. The source release excluded 114 short annotation spans, 75 sequences with unresolved subjects or cuts, 54 without decodable media, 15 at native rates below the release minimum of 15 Hz, nine without a raw pose, four quarantined references, one out-of-range span and one incomplete clock. The new pipeline lost another 24 that were too short or fragmented for the 24-sample grid, 122 without a window passing the quality checks and 79 whose passing windows conflicted with other selected native times. The retained cohort is conditional on those choices. The release minimum also excludes some potentially usable low-frame-rate clips for a 10 Hz task. [Sequence-level audit with exclusion reasons](../../artifacts/draft04_coverage/sequences.csv)

## How the forecast changes across contexts

Each of five fits uses only normal recordings outside the test fold. A fixed ridge regression uses the latest available posture and observation flags for eight leg joints to predict displacement over 0.1 to 0.8 seconds. The regularization coefficient is 10. Each training group receives equal total weight, distributed equally to its sequences and then their windows. Both the learned forecast and persistence use the same prefix anchors, future queries and observed targets. Each leg contributes half the window error. We average windows within sequence, sequences within upload and uploads within related recording group to summarize performance. The interval for a paired difference resamples recording groups 10,000 times with fixed fits. It does not include refitting variability. The per-folder and per-view comparisons are exploratory and unadjusted for multiplicity. [Model](../../worldmodels/v2_models.py) and [transport analysis](../../worldmodels/draft04_coverage_transport.py)

| Evaluation panel | Groups | Persistence MSE | Posture MSE | Improvement and 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Normal | 26 | 0.11433 | 0.06171 | +0.05261 [0.03513, 0.07294] |
| Four focal non-normal folders | 52 | 0.05337 | 0.06304 | −0.00967 [−0.03035, 0.00472] |
| Seven other contexts | 202 | 0.06707 | 0.07696 | −0.00989 [−0.01783, −0.00215] |
| Groups absent from draft03 | 201 | 0.06654 | 0.07629 | −0.00975 [−0.01757, −0.00188] |
| All folders | 275 | 0.06918 | 0.07343 | −0.00424 [−0.01162, 0.00271] |

MSE is mean squared coordinate error in squared prefix-torso units. A positive difference favors the learned forecast. Of 26 normal groups, 25 had lower error with the learned forecast, and the average decrease was 46.0%. Average error increased in the seven other contexts. The physical tasks, camera views, walking aids and source populations vary together. These data cannot tell us how much each factor accounts for. The per-view and visible-assistance results describe these settings separately, although a recording can contribute to several strata. [Panel estimates](../../artifacts/draft04_coverage/transport.csv) and [recording contexts](../../artifacts/draft04_coverage/recording_context.csv)

Draft03 evaluated 456 sequences from 91 uploads. Of these, 397 sequence IDs and 86 upload IDs recur here. After grouping visually related material, 201 groups in the present evaluation have no known connection to an upload in the previous evaluation. They contain 892 retained sequences from 222 uploads. The model is refitted within the new grouped folds. The subset tests those cross-validated forecasts on recordings absent from draft03, without transporting historical model weights. This panel still shares the GAVD selection process and pose measurement system. The five focal folders are observational labels. Some other folders describe demonstrations or tasks unrelated to disease. None of the panels establishes patient-disjoint validation, population prevalence, diagnostic accuracy or treatment response. A patient-level generalization claim would require independently recruited people with known identities and a documented clinical reference. [Overlap and fold assignments](../../artifacts/draft04_coverage/transport_identity.json)

## Does the camera-view mix change the result?

After seeing the overall estimates, we wrote an analysis rule to give four common camera directions equal weight. We retained sequences labeled with one of front, back, left side or right side. For each panel and direction, we averaged the paired forecast gain over the contributing recording groups, then took the mean of the four direction means. A recording group may contain sequences with several camera directions. The bootstrap drew whole groups within panel and used identical multiplicities across the four directions, preserving that dependence. Every one of the 10,000 replicates retained support in all four directions. [Frozen analysis rule](../../artifacts/draft04_coverage/view_standardization_protocol.json)

| Panel | Windows included / excluded | Groups in front, back, left, right | Ordinary gain on these windows | Equal-view gain and 95% interval |
| --- | ---: | --- | ---: | ---: |
| Normal | 306 / 10 | 15, 9, 10, 16 | +0.04863 | +0.04733 [0.03377, 0.06221] |
| Four focal non-normal folders | 999 / 3 | 40, 32, 14, 18 | −0.01045 | −0.01670 [−0.07569, 0.01505] |
| Seven other contexts | 3,120 / 20 | 91, 57, 91, 102 | −0.01049 | −0.00702 [−0.01475, 0.00043] |

The normal-group advantage persists after standardization. In the seven other contexts the point estimate still favors persistence, although the interval now includes zero. The comparison applies only to sequences with one of the four canonical view labels. An annotation such as “front” can still include differences in distance, zoom, camera motion, equipment and walking task. Reweighting cannot isolate a causal effect of camera position or disease. [View-specific denominators and gains](../../artifacts/draft04_coverage/view_cells.csv) and [standardized results](../../artifacts/draft04_coverage/view_standardized.csv)

## Do overlapping labels or exercise recordings change the comparison?

The source-time scheduler gives each kept window the label of the selected sequence. We audited its inclusive native-frame range against the raw annotation ranges for every *other* label in the same upload. We found 42 windows from nine retained sequences in upload `wRntYsztIEY`. In 22 windows, the selected annotation was “abnormal” and the intersecting annotation was “cerebral palsy.” The reverse occurred in 20 windows. Both sequence IDs and their intersection remain in a separate provenance ledger. Overlapping images alone cannot tell us whether the annotators meant the same person. [Intersection ledger](../../artifacts/draft04_coverage/cross_label_intersections.csv)

We removed all 42 windows without assigning a replacement label or changing the original schedule. The sensitivity retained 4,416 windows from 1,367 sequences, 314 uploads and 274 groups. All normal training and normal test observations remained the same. Across the four focal non-normal folders, the posture gain relative to persistence was −0.01015 [−0.03186, 0.00464] in 51 groups. The seven other contexts gave −0.00985 [−0.01777, −0.00208] in 201 groups. Across these latter groups, the fixed half step still improved on persistence by 0.01054 [0.00734, 0.01397] and on the full learned step by 0.02336 [0.01793, 0.02901]. The adaptive weight's gain over the half step was −0.00034 [−0.00225, 0.00154]. The signed-direction contrast on normal groups retained its original point estimate and win count. We recovered the signed contrasts by refitting with the identical normal training observations. [Posture transport](../../artifacts/draft04_coverage/cross_label_transport.csv), [half-step contrasts](../../artifacts/draft04_coverage/cross_label_mixture.csv) and [signed contrasts](../../artifacts/draft04_coverage/cross_label_direction.csv)

Exercise contributes 90 recording groups to the original seven-context panel. When we excluded this annotation in a separate post hoc sensitivity, the six remaining contexts favored the learned posture forecast by 0.00886 [0.00254, 0.01495] across 112 groups. Exercise alone favored persistence, with a posture gain of −0.03322 [−0.04795, −0.01885]. The direction of transfer therefore depends on the mix of tasks. The two estimates address different target populations. [Exercise sensitivity with and without cross-label intersections](../../artifacts/draft04_coverage/exercise_transport_sensitivity.csv)

## Replay

From the repository root, open the executed tutorial or regenerate it using a Python 3.12 environment with the experiment dependencies. The notebook needs the annotated CSVs, the reviewed local pose release and measured clocks under `experiments/aaai-astad/artifacts/draft04/cohort/`, the media and model for its worked example, and the saved panel in `experiments/aaai-worldmodels/artifacts/draft04_coverage/`. The annotation-overlap sensitivity also uses the adaptive analysis in notebook 29 and checks its saved window errors before recomputing the paired effects. The upstream cohort receipt identifies the missing inputs on a machine without these local resources. The shell commands below use the compatible environment that executed this tutorial.

```bash
cd experiments/aaai-worldmodels
PYTHONPATH=. ../aaai-astad/.venv/bin/python -c 'from worldmodels.draft04_coverage import prepare; prepare()'
PYTHONPATH=. ../aaai-astad/.venv/bin/python -c 'from worldmodels.draft04_coverage_transport import run; run()'
PYTHONPATH=. ../aaai-astad/.venv/bin/python -m worldmodels.draft04_coverage_view
PYTHONPATH=. ../aaai-astad/.venv/bin/python -m worldmodels.draft04_coverage_overlap
PATH="$PWD/../aaai-astad/.venv/bin:$PATH" ../aaai-astad/.venv/bin/python scripts/draft04_coverage_notebook.py
```

The notebook performs its replay in temporary directories. It checks all 1,601 accepted pose and clock hashes, rebuilds and compares the sequence and window membership, checks the three numerical arrays exactly, verifies disjoint source intervals and fold isolation, then refits the posture model and compares the complete transport table. [Cohort identity](../../artifacts/draft04_coverage/cohort_identity.json) and [transport identity](../../artifacts/draft04_coverage/transport_identity.json)
