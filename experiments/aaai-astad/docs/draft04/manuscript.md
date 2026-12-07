---
title: "Limits of Cross-Leg Reconstruction for Gait Anomaly Detection"
abstract: |
  An ankle disappears behind the other leg during a step. Estimating its path might recover an unusual movement or smooth it away. In a cohort of 135 normal gait sequences from 28 recordings, a ridge predictor using both legs reduced mean squared error by 19.5% relative to a matched own-leg correction when neighboring joints were hidden. Both predictors trained on random gaps. Training on anatomical gaps lowered error by a further 7.7% on the grouped task (post hoc 95% interval, 6.4% to 9.0%, conditional on the fitted models). The gain on scattered gaps was uncertain. In two new fits that held gap size and timing constant, exchanging which ankle and forefoot were hidden during training gave lower error on grouped targets. A separately fitted laboratory model improved angle estimates in 109 of 128 healthy participants when it used both legs. We then asked whether filling the gap helped rank unusual gait. Of 578 gait sequences from the normal and four condition groups, 566 supplied measurable movement in all eight gap scenarios. Across 94 recording scores, both-leg repair changed the area under the receiver operating characteristic curve (AUROC) from 0.532 to 0.503 (paired difference -0.029, 95% interval -0.133 to 0.057). Across 178 laboratory walking trials, the corresponding difference was -0.006 (-0.029 to 0.016). The opposite leg helped recover some hidden movements, while the ranking comparisons gave no clear advantage for filling the gap.
---

# Introduction

When an ankle disappears for half a second, two plausible estimates of its path can give different accounts of the same step. A straight line between the visible endpoints may cut across the ankle's arc. A predictor trained on normal walking may recover the arc if the other foot reveals where the person is in the step. The same predictor might also insert a familiar movement where the person made an unusual one.

We examine that possibility by giving a detector several versions of the same recording. Each has exactly the same segment hidden. One version retains the observations outside the gap. Others add a straight-line estimate or the output of a predictor that sees one or both legs. Every version passes through the same fitted movement score. This experiment makes it possible to ask whether restoring coordinates changes the relative order of entire recordings. A small coordinate error by itself cannot answer that question.

The distinction matters for gait. Short steps can repeat regularly in Parkinson's disease [@morris1994hypokinesia]. People after stroke can bring their step lengths closer together while maintaining different movements on the two sides [@stroke2020]. Different patterns of knee flexion occur in spastic diplegia [@rodda2004], and a person with Duchenne muscular dystrophy may move the trunk to compensate for difficulties elsewhere [@vandekerckhove2025dmd]. We therefore retain movement size and posture, measure the two sides separately, and keep a common clock. A projected landmark does not identify weakness, the affected side, or an underlying diagnosis.

# Related work

Fine-Grained Self-Supervised Gait Abnormality Detection models unusual posture and timing with reconstruction and prediction modules [@duan2024fsgait]. GenGait trains a masked autoencoder on normative walking from 150 adults recorded with a markerless multi-camera system. It uses random and structured training masks and hides individual joints at inference to assess inconsistency before generating a corrected trajectory [@motta2026gengait]. Our web-video experiment uses projected coordinates from an annotated person in each view. We ask what happens to a fixed recording-level movement score when several joints on the same leg disappear together. Joint-level correction in a calibrated capture system and ranking heterogeneous web recordings have different units, targets and populations.

Do and colleagues hide connected regions of the skeleton for a period of time within a larger system for learning action representations [@do2026slim]. This motivates a control that preserves the number and types of hidden joints but moves some of them to the other leg. Masked Motion Prediction directs hiding toward movement and learns to predict displacement [@mao2023mamp]. Anand and colleagues construct complementary views using high and low motion together with joint connectivity [@anand2026]. We adapt motion weighting only during training and keep a coordinate target throughout. A Skeleton Joint Embedding Predictive Architecture can predict a learned representation instead [@abdelfattah2024sjepa]. The ridge experiment gives every model the same measurable answer.

# Recordings and participants

The Gait Abnormality in Video Dataset (GAVD) contains annotated intervals from publicly available videos [@ranjan2025gavd]. Its 12 folders contain 1,874 sequences from 348 distinct uploads. Our focal population compares normal recordings with the Parkinsons, stroke, cerebral palsy and myopathic folders. Their annotations cover 103 uploads and 666 sequences. A second comparison includes all 11 non-normal folders with the same scoring rule. One cerebral palsy recording also has sequences in the generic abnormal folder. We calculate one score from all its eligible sequences and use that score in both endpoints. The folder names describe the source annotations and lack independent clinical adjudication.

The focal media manifest lists 100 available uploads. We located a same-ID file for each. None matched the fingerprint in that manifest. A separately recovered registry pinned the original bytes used in the earlier prediction experiment. All 304 registry recordings matched a current original, including the 90 historically eligible focal recordings. Searching alternative locations also recovered one exact focal-manifest match, which restored a playable video where a same-ID file had contained only subtitles. We checked decoded dimensions, times and the annotated person and extracted new poses for the repair experiment. Four flagged normal sequences from one upload remained in quarantine. Across the catalog, 1,686 candidate sequences entered extraction. Alignment, pose and clock checks retained 1,601 sequences, of which 1,580 supplied at least one normalized joint position. After screening the complete interval schedule and requiring support in all eight scenarios, the focal comparison included 578 gait sequences, 1,832 scheduled windows and 94 recording scores. There were 29 normal and 65 abnormal recordings in 80 groups. We placed related demonstrations together and combined confirmed duplicate footage into a single score. A sensitivity retained one upload per duplicated recording.

A second dataset provides synchronized laboratory measures from 138 healthy adults and 50 stroke survivors [@vancriekinge2023dataset]. We selected the lexically first numbered walking trial for each participant before fitting. We verified both public archive checksums and the angle labels and units inside each selected file. Ten healthy participants had no eligible window. The remaining 128 healthy adults and 50 stroke survivors supplied 264 nonoverlapping windows. We fitted a separate set of predictors and movement scores to these angles.

# The missing-leg experiment

## What is visible to the predictor?

Each annotated body box is scaled to the decoded frame, and BlazePose estimates landmarks inside the crop [@bazarevsky2020blazepose]. We restore pixel coordinates in the original image and retain the time, bounds and confidence. A missing detection, confidence below 0.5, or a point outside the image makes that joint unavailable. In the accepted sequences, 13,182 of 5,797,614 confident joint observations fell outside the decoded image. We resample only between adjacent valid observations at 15 hertz. The two shoulders, elbows, wrists, hips, knees, ankles, heels and forefeet form 16 joint trajectories.

Within each annotated sequence, consecutive windows have 32 samples and share no samples. Each spans 31/15 seconds from its first sample to its last. Some annotations overlap within the same upload. We therefore also scored a schedule that retains disjoint time intervals across annotations, keeping the earliest window first. The normal fitting windows were already disjoint on this clock. A token contains four samples of one joint. The midpoint of the two visible hips defines the origin in each frame. The median distance between the shoulder and hip midpoints in the first half of the window defines its scale. We preserve left and right on their original shared clock. Ankle velocities use successive positions 1/15 second apart on the original walking clock. In the completion experiment we first define this body frame, then mask tokens. Its hip and shoulder reference can therefore use measured anchors whose tokens are later hidden. In the detector experiment we hide distal joints on the raw clock and keep the hip and shoulder anchors visible wherever the video supplies them. Natural gaps persist, and no other window or repaired value supplies additional context for a second prediction.

## How the training controls work

A ridge predictor first estimates a missing token from the visible target leg. Two corrections share that fitted baseline. One receives additional summaries of the target leg, and the other receives features from the opposite leg. Each learns the difference between the baseline prediction and the measured answer. The two corrections have the same number of input columns. Their effective ranks can differ, so the comparison concerns these specific fitted predictors.

Uniform training hides 64 of the 128 tokens. Anatomical training starts with one of 16 equally likely, disjoint eight-token regions and adds 56 tokens chosen uniformly from the other 120. Each position therefore has hiding probability $1/16+(15/16)(56/120)=1/2$. For a matched control we copy each finished mask and exchange its left and right ankle columns and its left and right forefoot columns (Figure \ref{fig:mask}). The joint values and the correct answers stay in their original columns. A separate evaluation bank applies the same exchange to the scored cores. We include whole-joint training and a motion-weighted training comparison. In the latter, high within-token displacement receives greater sampling weight. Reassigning the masks across different fitting-normal sources preserves the masks while breaking their association with the original movements. All evaluation masks are chosen independently of hidden values.

\begin{figure*}[t]
\centering
\includegraphics[width=0.91\textwidth]{figures/paired_masks.pdf}
\caption{A paired masking example. Columns are consecutive four-sample time patches. Rows are the 16 joints in their fixed order, with the two sides adjacent within each joint type. The underlying trajectories stay fixed. Teal marks the eight scored positions in each panel. Pale cells are hidden but do not contribute to this comparison. Swapping the ankle and forefoot rows between sides changes which neighboring joints disappear together while preserving the number hidden at each time and for each joint type.}
\label{fig:mask}
\end{figure*}

## From a gap to a recording score

During the detector challenge we hide the knee, ankle, heel and forefoot of one side for eight samples. We enumerate two sides and four start positions (0, 8, 16 and 24). This leaves just eight of 128 tokens artificially hidden, compared with 64 in the prediction evaluation. We apply the gap before computing features. Endpoints outside the gap must both be visible for direct interpolation. A learned correction uses the remaining measurements in that window and leaves an unsupported repair missing. Original values are retained separately for measuring error.

Sixteen movement descriptors summarize projected knee angle, ankle excursion and ankle velocity on each side, trunk inclination, and left–right differences. On clean fitting-normal windows we estimate the median for each missing descriptor, robust feature scales and a shrunk covariance matrix. The score is the squared Mahalanobis distance divided by 16. For each scenario we average the descriptors first within each sequence, then across sequences of a recording, before calculating the distance. We average the eight distances for each upload. When two uploads contain confirmed copies, we take their mean score once. Sensitivity analyses keep one representative upload or pool sequence descriptors across copies before computing the distance. We retain all scenarios including those that need the frozen imputer. The paired video endpoint requires visible knee or ankle support on the challenged side in all eight scenarios.

We compare both-leg anatomical repair with visible-only scoring within each of four grouped outer folds. Higher scores indicate a greater departure from the fitting normals. The area under the receiver operating characteristic curve (AUROC) measures how often an abnormal recording ranks above a normal recording, with half credit for ties. Each fold is weighted by its number of eligible normal–abnormal pairs. The paired interval resamples recording clusters within fold and class, keeping the scores from all methods together. The interval conditions on the fitted models. Separate fitting draws examine how the estimate changes when training changes. We reserve distinct normal reference groups and select predictor settings only on grouped inner splits of fitting normals.

The laboratory challenge leaves the hips visible and hides knee and ankle flexion on one side at the same four starts. It estimates separate angle models with healthy participants only. Anatomical training chooses two angle types on the same side for two patches and adds 20 randomly hidden tokens to that four-token core. The exchanged control swaps ankle columns. The movement score uses the median and interquartile range of each of the six angles. Within each outer fold, 76 healthy participants fit the models, 20 are reserved, and 32 enter testing. We also repeat the ranking on 45 previously selected same-sex pairs whose ages differ by at most five years. Walking speed can still differ within those pairs.

# Results

## Recovering hidden coordinates

On the earlier grouped task, both models trained on random masks, and their held-out answers were identical. Across 28 normal uploads, mean squared error fell from 0.08077 with the own-leg correction to 0.06502 with the both-leg correction, in squared torso lengths. This is a 19.5% reduction. Keeping the both-leg predictor and changing training from random to anatomical masks reduced the error further to 0.06001. Twenty-seven recordings improved. Its relative reduction of 7.7% had a post hoc fixed-fit 95% interval of 6.4% to 9.0%. On scattered targets the reduction was 0.8%, with an interval from -1.0% to 2.6% (Figure \ref{fig:loss}). Relative reductions here are ratios of mean recording errors.

\begin{figure*}[t]
\centering
\includegraphics[width=0.9\textwidth]{figures/paired_losses.pdf}
\caption{Each dot gives the difference between two mean squared errors for one of the same 28 normal recordings. Values above zero favor the both-leg correction in the first column and anatomical training in the other two. Each diamond averages 28 paired differences in squared torso lengths. The first column subtracts both-leg error from own-leg error. The other columns subtract anatomically trained error from randomly trained error. The comparison holds hidden answers fixed within each column. A visibly similar training and evaluation gap carried the clearest training advantage.}
\label{fig:loss}
\end{figure*}

In the earlier laboratory completion experiment, mean held-out angle error fell from 201.0 to 190.6 squared degrees. The benefit occurred in 109 of the 128 healthy participants. The relative reduction was 5.2% (post hoc 95% interval, 3.6% to 6.7%). The historical video timing controls give a different picture. All 24 outer checks failed prediction adequacy on the exact paired inputs, despite sufficient recording counts. A response to a timing shift in these sparse inputs provides no reliable measure of coordination.

The new mask comparison held gap size, timing and joint types constant. All three test sets had enough measured targets in the same 27 normal recordings. On grouped gaps, the mean squared error after exchanged-mask training minus the error after anatomical training was -0.00576 squared torso lengths (fixed-fit 95% interval, -0.00914 to -0.00287). The corresponding difference was -0.00102 on exchanged gaps and -0.00106 on scattered gaps. Comparing the training effect across grouped and exchanged gaps gave a difference of -0.00474 (-0.00765 to -0.00213). The grouped estimate was -0.00616 on the second training draw. Negative values favor the exchanged masks. Across both training draws, the inner-fold tests set the opposite-leg correction to zero in 2 of eight anatomical fits and 0 of eight exchanged fits. These fallback decisions enter the reported means. On grouped targets, mean squared error was 0.0815 after motion-weighted training and 0.0762 after reassigning its masks across fitting normals. Whole-joint and uniformly random training gave 0.0856 and 0.0762, respectively. Each comparison used the same 27 normal recordings.

## Does filling the gap improve ranking?

The previous detector combined a movement score with a score based on how much the opposite leg helped prediction. The movement score alone reached an AUROC of 0.694 across 457 focal gait sequences aggregated into 90 recordings. Giving the two scores equal weight lowered AUROC to 0.576. The corresponding laboratory values were 0.958 and 0.892. Those comparisons used prediction errors as an additional score. The new comparison changes the observations from which the movement score itself is computed.

The focal estimate used 94 recordings with observations in every scenario. Visible-only scoring reached 0.532, and anatomical both-leg repair reached 0.503. Their difference was -0.029 (95% interval, -0.133 to 0.057). A second training draw gave -0.033 (-0.144 to 0.061). The other focal AUROCs were clean input 0.567, interpolation 0.512, own leg 0.497, both legs, exchanged 0.501. Figure \ref{fig:ranks} shows how the repair comparison changes with the choice of control. Giving each of the four conditions equal weight gave a repair AUROC of 0.485.

\begin{table*}[t]
\centering
\begin{tabular}{lrrrrrr}
\toprule
Endpoint & Normal & Abnormal & Visible AUROC & Repair AUROC & Repair AP & Prevalence \\
\midrule
Parkinsons & 29 & 10 & 0.458 & 0.500 & 0.358 & 0.256 \\
Stroke & 29 & 17 & 0.590 & 0.525 & 0.529 & 0.370 \\
Cerebral palsy & 29 & 10 & 0.389 & 0.375 & 0.348 & 0.256 \\
Myopathic & 29 & 28 & 0.578 & 0.540 & 0.515 & 0.491 \\
Focal & 29 & 65 & 0.532 & 0.503 & 0.712 & 0.691 \\
Broad & 29 & 288 & 0.577 & 0.518 & 0.918 & 0.909 \\
\bottomrule
\end{tabular}
\caption{Recording-level ranking on common observable support in all eight scenarios. Repair uses both legs and anatomical training. Average precision (AP) is averaged across the four folds. Each condition reuses the supported normal recordings. Focal includes the four named condition folders and broad includes all non-normal folders. Estimates refer to the reviewed intervals.}
\label{tab:video}
\end{table*}

Keeping only intervals with a focal-folder annotation gave a difference of -0.029 (-0.133 to 0.057) across 570 scheduled sequences. Selecting one reviewed interval per upload gave a difference of -0.045 (-0.108 to 0.008) across 87 scheduled sequences. Enforcing disjoint intervals on each upload's clock left 543 sequences with measurable movement in all eight scenarios. The strict paired difference was -0.018 (-0.121 to 0.069). Keeping one upload per confirmed copy group on this schedule gave -0.015 (-0.119 to 0.071).

A comparator using only view and observation availability reached 0.342 AUROC on the same focal evaluation. Scoring only available descriptor dimensions gave an anatomical-repair AUROC of 0.503. When only one ankle was hidden, this repair reached 0.545. In the fitting normals, 8 of 3935 natural gap runs had all four challenged joints missing for exactly eight samples. Natural gaps have no coordinate ground truth. Requiring all four hip and shoulder landmarks to stay visible left 0 natural runs of that duration. The simulated gaps therefore provide limited evidence about occlusion as it occurs in practice.

\begin{figure*}[t]
\centering
\includegraphics[width=0.76\textwidth]{figures/ranking_effects.pdf}
\caption{Change in anomaly ranking after repairing a hidden leg segment with both legs and anatomical training. A positive difference means the repaired input ranks abnormal gait above normal gait more often than the named comparator. The three video comparisons reuse 94 recording scores from 578 scheduled gait sequences, of which 566 supplied measurable movement in all eight scenarios. The laboratory comparisons use 178 walking trials and a subset of 45 matched participant pairs. Bars give paired 95\% intervals conditional on the fitted models.}
\label{fig:ranks}
\end{figure*}

In the laboratory repair test, visible observations reached an AUROC of 0.955 across 178 participants. Direct interpolation reached 0.951, the own-leg correction reached 0.953, and the both-leg corrections reached 0.949 with anatomical training and 0.946 with exchanged training. Clean windows reached 0.961. The paired change from visible-only scoring was -0.006 (conditional 95% interval, -0.029 to 0.016). A second training draw gave a difference of -0.013 (-0.040 to 0.010). Among 45 age- and sex-matched pairs, the first draw gave a difference of -0.002 (-0.028 to 0.024).

On the new laboratory gap, mean healthy-participant error was 211.1 squared degrees for the own-leg repair and 218.3 for the both-leg anatomical repair. Stroke-participant means were 135.3 and 181.0 squared degrees, respectively. For both training policies, the first laboratory fold retained the uncorrected baseline because the fitted opposite-leg correction failed the inner selection rule. These errors concern the knee and ankle under a short unilateral gap. The earlier six-angle random-mask completion result used different targets and available observations. Figure \ref{fig:angle} shows how a local error can enter the calculation of movement size.

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figures/angle_example.pdf}
\caption{Left knee flexion in the first selected stroke participant's first eligible laboratory window. Shading marks eight samples hidden with the left ankle. Within the shaded gap, the dark curve shows the measured angle held back for checking. Both-leg repair (teal) and straight-line interpolation (dashed orange) use the visible window. They produce different estimates of how far the knee moved.}
\label{fig:angle}
\end{figure}

# Discussion

A relationship learned from normal walking helped recover several missing joints together in the earlier experiment. The size of that advantage depended on which joints remained available and on the controls used for comparison. A detector asks a further question. If inserting an estimated path changes the scores of a normal and an abnormal recording by similar amounts, their order may stay the same. If the estimate suppresses a large excursion, the order can even reverse. The scores measure the net effect of repair. They cannot identify which physiological process produced it.

These web recordings vary in view, assistance, clothing, camera motion and the number of visible strides. Several are instructional demonstrations. All 28 previously eligible normal uploads informed development. Related recordings stay together where footage or a participant can be linked, but unknown repetitions remain possible. When the ankle is naturally hidden, its position is unknown. Simulated gaps give a measurable answer at previously observed positions and consequently sample a different population of movements. A source-held-out result on this collection cannot establish performance on new patients at other clinics.

The laboratory test has known participant identities and measured joint angles. It covers healthy adults and stroke survivors in one acquisition setting. A single trial per person limits the range of movements represented, and matching age and sex leaves differences in speed and other clinical characteristics.

# Conclusion

In a cohort of 135 normal gait sequences, the opposite leg helped predict the paths of neighboring joints that disappeared together. Training on anatomical gaps improved on random masking for this task, although the new matched comparison favored exchanging the ankle and forefoot masks between sides. In the focal test, 566 of 578 gait sequences contributed measurements in every gap scenario. Filling the gap changed recording-level AUROC by -0.029 (95% interval, -0.133 to 0.057). Across 178 laboratory walking trials it changed participant-level AUROC by -0.006 (-0.029 to 0.016). Visible observations gave the higher ranking estimate in both settings. The intervals leave the direction and size of the effect uncertain.
