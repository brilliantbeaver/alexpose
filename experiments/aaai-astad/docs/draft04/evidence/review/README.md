# Independent checks of the gait recording study

The reviewer wrote the checks in this directory and did not write the cohort, predictor, detector, paper or slides. Review receipts record the input hashes they actually examined. Each receipt describes one version of the study.

## Counts, earlier results and the laboratory study

We read every per-condition sequence CSV, checked the source and sequence identifiers within each file, and deduplicated uploads across folders. There were 348 uploads and 1,874 sequences overall, and 103 uploads and 666 sequences in the five focal folders. Four sequences from `2LbERGI34lA` had a quarantine flag. We independently rehashed all 100 focal video files at their chosen cache paths. Ninety-nine retained their audited local fingerprint. The remaining file, `EHx08gSNfxQ`, had been recovered from an alternate cache and now matches the original manifest. The first candidate snapshot predates this recovery. [Annotation and source replay](reduced_independent_replay.json) · [Media rehash](media_and_interval.json) · [Recovery ledger](../cohort/alternate_originals.csv)

From the paired source losses for 28 normal recordings, the both-leg correction lowered average grouped-target error by 19.50% against the own-leg correction under uniform training. With the both-leg model, anatomical training lowered mean error by 7.71% against uniform training. An independent implementation of the original 1,000 resamples produced 6.36% to 9.00% conditional on the fixed fits. On the scattered bank the estimated reduction was 0.76%. Separate laboratory source rows showed an improvement in 109 of 128 healthy participants. The archived movement and combined scores yielded AUROCs of 0.694 and 0.576 in 90 focal recordings and 0.958 and 0.892 in 178 laboratory participants. [Source-row replay](reduced_independent_replay.json) · [Interval replay](media_and_interval.json)

For the new laboratory challenge we confirmed eight distinct scenarios per participant and regenerated every method's participant score from scenario rows. With seed 42 we obtained a visible-only AUROC of 0.955 and a both-leg anatomical repair AUROC of 0.94875 in 178 participants. The difference was −0.00625 overall and −0.00197 in 45 age- and sex-matched pairs. A second fit, seed 73, gave differences of −0.01250 and −0.00394 respectively. Identifiers and published rows were shared across methods. [Participant replay](reduced_independent_replay.json)

## Hidden observations and recording groups

We changed hidden pixel coordinates before confidence filtering, resampling or normalization. We also changed confidences across the acceptance threshold, including substitutions for naturally missing hidden measurements. Across 1,024 real window scenarios in the first focal run, the test altered 63,360 raw joint frames, including 4,426 missing or low-confidence observations. Every normalized model input, each of five repair outputs and all 16 descriptors remained equal. Across those outputs, all 4,915,200 coordinate values outside the artificial gap retained their values or missingness. [Raw perturbation and results](reduced_independent_replay.json)

The first screen compared three frames from one interval per upload across 325 candidate uploads. We inspected a contact sheet for all ten close pairs. Nine were already grouped. Two Parkinsons uploads, `_Wn9oYGpRdM` and `t1IkEAkBSz4`, shared hallway footage despite originally occupying folds 1 and 3. The cohort team independently aligned three matching takes. Its temporal-difference correlations ranged from 0.824 to 0.914. **Major finding.** The initial 87-recording focal result treated the shared footage as independent. Its numerical calculation reproduces, but its sampling unit fails the footage check. The corrected roles assign one recording to both uploads and hold it out in fold 1. [First screen](perceptual_candidates.csv) · [Frame alignment](../cohort/footage_pair_motion.csv) · [Revised roles](../detection/reviewed_catalog_roles.csv)

## Commands

Run these commands from `experiments/aaai-astad` in its Python 3.12 environment. The media checks require the local originals. The raw perturbation check needs the relevant saved normal-only checkpoints.

```bash
.venv/bin/python docs/draft04/evidence/review/check_media_intervals.py
.venv/bin/python docs/draft04/evidence/review/inspect_footage.py
.venv/bin/python docs/draft04/evidence/review/screen_ranges.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python docs/draft04/evidence/review/replay.py --label original_focal
OPENBLAS_NUM_THREADS=1 .venv/bin/python docs/draft04/evidence/review/replay.py --roles detection/reviewed_catalog_roles.csv --detection detection/corrected_focal/seed_42 --label corrected_focal
```

## Recheck after grouping the shared footage

The revised role table groups 15 documented filming series. Within each outer fold, no recorded group spans fitting, reference and test samples. The two Parkinsons uploads now have the same recording identity and outer fold. These checks apply to the relationships documented in the registry. Participant identity across all web videos remains uncertain. [Role table](../detection/reviewed_catalog_roles.csv)

For the corrected focal sensitivity `3b8420749a73dad66024`, we verified all 15 run-output fingerprints and regenerated each of the 1,118 recording-method scores across both challenges from 9,048 individual scenario rows. With 25 normal and 61 abnormal recordings, visible-only and anatomical both-leg repair AUROCs were 0.631016 and 0.585561. Their difference was −0.045455. The published conditional 95% interval was −0.10791 to 0.00802. Our independent sampler used 4,500 draws and seed 1371 and yielded −0.10946 to 0.00356. Direct interpolation gave 0.614973 and own-leg repair gave 0.585561. We also reproduced the four condition AUROCs and average precisions from the recording rows. Raw perturbation passed in another 1,024 real scenarios, covering 63,088 raw hidden joint frames and 4,170 originally missing or low-confidence measurements. These results cover the one-interval focal sensitivity. [Independent receipt](corrected_focal_independent_replay.json) · [Published intervals](../detection/corrected_focal/seed_42/paired_intervals.csv)

**Clarification resolved.** Counts of natural gaps include unavailable normalized coordinates following loss of an anchor and can be truncated by a 32-sample window boundary. The analysis now describes both features and counts each contributing fitting source once in the public summary. [Detector methods](../detection/README.md)

## Wider footage screen

We decoded three quarter-spaced frames from each of 1,667 candidate intervals in 325 uploads. Under the original role table, a direct or mirror-image comparison produced 41 close pairs in different groups. We inspected all four contact sheets. One pair was the shared Parkinsons footage already addressed above. Thirty-seven pairs showed a similar clinical teaching setting with the same wall, floor, watermark or chairs and differences in appearance, clothing or walking scene. Three pairs showed clearly different settings. The thumbnails provided no additional confirmed copied take. This screen can miss short overlaps, a changed crop or different filming sessions with the same person. A teaching facility recurred in several folds and can contribute shared background and capture characteristics. The screen took 563 seconds on this host. [Pair decisions](range_adjudication.csv) · [Candidate interval and frame IDs](range_candidates.csv) · [Producer and input fingerprints](range_screen.json)

This review covers the historical source rows, laboratory scenario rows, the corrected one-interval focal run and the stated footage schedule. The review of the integrated full-schedule package will require its exact revision and full-run inputs.

**Two additional duplicate recordings escaped the perceptual screen.** The cohort reviewer nominated two pairs after examining more of the videos. We independently decoded seven frames in each of ten annotated intervals. Two abnormal-folder compilations, `HHFuTpVvRCI` and `TNeeovY4qNU`, share three takes with matching performers, movements, camera progression and scenery. The exercise videos `Ki3E1EKKDh0` and `XWaVMuR_o8w` share two moving takes of a trainer, including the trainer's position relative to a poster and two exercise balls. Cropping, zoom, aspect ratio and overlays differ across copies. We requested one recording identity per pair before the broad ranking is interpreted. Both pairs lie outside the focal endpoint. The changes leave the 86-recording focal sensitivity numerically intact. The command below reproduces the local review panel. [Intervals and fingerprints](nominated_footage_decisions.json)

```bash
.venv/bin/python docs/draft04/evidence/review/check_nominated_footage.py
```

## Full normal-source completion and laboratory replays

For the video mask study `1efe49eb061c780c78f9`, we checked fresh poses and clocks for 229 accepted normal intervals from 29 uploads. Their annotated intervals did not overlap within an upload. They yielded 474 scheduled windows. A total of 447 windows contained at least one finite normalized coordinate, and 413 passed the fitting-window rule. A related cohort count of 464 gives all scheduled windows in the 220 intervals that contained some observable movement. The two counts measure different things. Across all three evaluation banks, 27 recordings in 26 groups had four distinct patches for each of eight leg landmarks. `DfRhvdCiUJk` and `JD1AGVpftps` lacked common support. We rebuilt all 324 eligible source, bank and training-policy rows for the anatomical and exchanged policies across two seeds. The largest absolute discrepancy in mean squared error was below 1.0 × 10⁻¹⁶. [Full completion replay](full_mask_replay.json)

Exchanged training yielded lower error on the grouped evaluation bank than anatomical training. The difference, exchanged minus anatomical, was −0.00576 squared torso lengths with a fixed-fit 95% interval of −0.00914 to −0.00287 for seed 42. On the exchanged bank the difference was −0.00102. The grouped-minus-exchanged interaction was −0.00474 (−0.00765 to −0.00213). With seed 1042, the interaction was −0.00519 (−0.00748 to −0.00317). Resampling the same sources for all banks kept the interaction paired. These results do not support an advantage specific to matching the anatomical training pattern. [Source losses and both resampling checks](full_mask_replay.json)

For the laboratory study, we verified the hashes of both archives and all 188 selected motion-capture trials. The 264 accepted windows from 178 participants matched the regenerated angles. We replayed 1,424 held-out participant scenarios per seed using saved normal-only models, calculated the 12 descriptors and the distance, and reproduced the published recording scores to within 1.5 × 10⁻¹⁴. Replacing the hidden angle values before repair had no effect on any gapped method. The 45 historical pairs matched the frozen ledger, contained one healthy and one stroke participant in the same outer fold, and used each participant once. The historical demographic audit supplied the age and sex criteria. Individual ages and sex were not re-extracted in this review. [Laboratory replay](full_laboratory_replay.json)

Both-leg anatomical repair changed laboratory AUROC by −0.00625 (fixed-fit 95% interval −0.02939 to 0.01563). Among the 45 matched pairs the difference was −0.00197 (−0.02761 to 0.02367). We reproduced both original intervals and repeated resampling with another seed and 5,500 draws. The second fitted model gave an overall difference of −0.01250 (−0.04002 to 0.01000). [Participant differences, squared-degree errors and replay hashes](full_laboratory_replay.json)

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python docs/draft04/evidence/review/recheck_full_masks.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python docs/draft04/evidence/review/recheck_laboratory.py "$EXTERNAL_HISTORICAL_RUN"
```

## Full all-folder detector

From 1,601 accepted clocks on 321 uploads, we independently enumerated the 5,892 scheduled windows in run `d5a081910531d2d88f46`. Within uploads there were 655 cross-annotation window intersections across 17 abnormal uploads. The strict chronological rule removed 390 windows and retained 5,502. It kept every one of the 474 normal windows. The final registry groups all four confirmed pairs under four distinct recording identities and places each of 20 linked filming series in a common group. We checked the fitting, reference and test roles in every outer fold. [Clock and group replay](full_clock_and_roles.json)

For each training seed, all 33,384 individual scenario scores across both challenges regenerated all 4,121 recording-method scores. We checked the full output hashes. The focal comparison included 29 normal and 65 abnormal recordings in 80 groups. Its 453 within-fold normal–abnormal pairs gave an AUROC of 0.53201 for visible-only scoring and 0.50331 for both-leg anatomical repair. The paired difference was −0.02870 (fixed-fit 95% interval −0.13311 to 0.05651). On the broad endpoint, 317 recording identities in 277 groups gave a difference of −0.05920 (−0.14192 to 0.01739). An independent 5,500-draw bootstrap agreed with the original inference. Focal and broad intervals include zero for both fitting seeds. [First fit](full_detector_42.json) · [Second fit](full_detector_1042.json)

Under the strict chronological rule, the first fit gave differences of −0.01766 in the focal comparison and −0.05773 in the broad comparison. The focal interval was −0.12129 to 0.06903. The broad interval was −0.13961 to 0.01864. We also independently counted the contributing sequences for the primary schedule. For both-leg anatomical repair, 566 of the 578 focal sequences and 1,580 of the 1,601 broad sequences supplied a finite descriptor in every scenario. These counts describe pre-imputation support at the sequence level. [Strict first fit](full_detector_42_strict.json) · [Strict second fit](full_detector_1042_strict.json) · [Sequence counts](full_sequence_counts.json)

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python docs/draft04/evidence/review/recheck_full_detector.py
for seed in 42 1042; do
  OPENBLAS_NUM_THREADS=1 .venv/bin/python docs/draft04/evidence/review/recheck_full_detector.py --seed "$seed"
  OPENBLAS_NUM_THREADS=1 .venv/bin/python docs/draft04/evidence/review/recheck_full_detector.py --seed "$seed" --strict
done
OPENBLAS_NUM_THREADS=1 .venv/bin/python docs/draft04/evidence/review/recheck_sequence_counts.py
```

## Final independent signoff, 20 November 2026

**Accepted revision `595e35fc1e2852ffa448d8c4072574e988f650909221b41e0723b5a891aa679a`.** We recomputed all 461 listed SHA-256 hashes and the hash of the resulting manifest. We read the editable manuscript, rendered and inspected all seven paper pages, and checked the abstract and conclusion against the independent replay results. The anonymous byline appears on page one, the references begin on page six and the PDF has no identifying author metadata. All five notebooks have numbered execution counts and persisted outputs. [Exact revision receipt](exact_revision_receipt.json) · [Authored artifact identities](../revision.json)

The revised cohort description now says “1,832 scheduled windows.” The methods explain the difference between windows that are disjoint within a sequence and windows that are disjoint across an upload. The abstract and conclusion correctly report 566 contributing sequences out of 578, the 94-recording focal comparison and its interval, and the 178-participant laboratory comparison and its interval. The historical normal cohort contained 135 sequences from 28 recordings. The claims about recovering hidden movement and uncertainty in recording-level ranking match the verified evidence. The source grouping, unknown clinical identities, simulated gaps and uncertainty conditional on the fits remain limitations of the study. The reviewer found no outstanding material issue in the reviewed revision. [Full recording replay](full_detector_42.json) · [Strict-clock replay](full_detector_42_strict.json) · [Laboratory replay](full_laboratory_replay.json)

```bash
.venv/bin/python docs/draft04/evidence/review/check_exact_revision.py 595e35fc1e2852ffa448d8c4072574e988f650909221b41e0723b5a891aa679a
```
