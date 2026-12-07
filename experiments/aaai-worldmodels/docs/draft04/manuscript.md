# How Far Should a Gait Model Move the Next Pose? Testing Observation Dynamics Across Walking Conditions

Alexander Mui, Theodore Mui, and Phil Mui

# Abstract

A movement model trained on typical walking must decide how far the next observation will depart from the current pose. We test this decision across 1,376 walking sequences in the Gait Abnormality in Video Dataset (GAVD). They come from 315 uploads that form 275 recording groups. A posture model trained on normal walking reduces mean squared coordinate error over the next 0.8 seconds by 46% relative to holding the last pose in 26 held-out normal groups. Across 202 groups from seven further contexts, its mean advantage reverses, driven by exercise recordings. In an exploratory follow-up, moving halfway toward the predicted pose reduces error by 15.6% relative to holding the pose in those contexts. Estimating a separate weight from each window’s recent past gives no clear additional gain. Reversing the signs of estimated image velocities also degrades forecasts, although supplying direction to a refitted model offers no clear advantage over movement magnitude. In a separate full-frame analysis, a low-movement score ranks external gait annotations with AUROC 0.779, yet a cutoff derived from GAVD flags none of 90 external participants. These results distinguish three requirements for a gait observation model: using movement information, forecasting under new recording conditions, and transferring a decision threshold.

# Introduction

Imagine seeing a knee in the same position in two video frames. In one, the leg is swinging forward. In the other, it is about to swing back. Current posture can constrain the next position, but the recent direction of travel might distinguish the two futures. A model that has learned this distinction should earn a lower error on observations it has never seen. Simply showing that its forecast changes when the direction is reversed gives weaker evidence. The reversal could put the model in a situation it rarely encountered during training.

The size of the predicted change matters as much as its direction. A transition learned from typical walking can move a knee too far when a person is taking small steps. Conversely, carrying the last pose forward misses movement during a large swing. Averaging these two forecasts offers a simple test. If recent video reveals which forecast to trust, an estimate based on the observed past should improve on an equal average. We test that possibility in recordings that differ in viewpoint, gait annotation, and assistance.

For a medical world model, a short prediction of visible movement serves a specific purpose. It tests whether a model of an observation can survive a change in how, or from whom, that observation was collected. A future model that predicts the effect of therapy would also need a patient state, a time-stamped intervention, and an outcome measured over an appropriate interval. The available videos let us investigate the observation step directly. They offer no comparable evidence about treatment response or disease progression.

Our study makes three empirical contributions. We compare the effect of reversing motion inputs with the benefit of adding those inputs to a separately trained predictor. We then measure how a transition learned from normal annotations behaves across the complete GAVD catalogue and test a rule for reducing its displacement. Finally, we carry an absolute movement cutoff into a separately collected gait dataset. Together these experiments locate where a promising result stops transferring, down to the recording groups and target coordinates on which each comparison rests.

# What Can a Gait Video Measure?

#### Neurological motivation.

Bilateral stepping provides a reason to study recent movement. Plotnik, Giladi, and Hausdorff measured the timing and variability of alternating steps in aging and Parkinson’s disease (Plotnik et al. 2007). Clark and colleagues recorded leg muscle activity after stroke and related reduced coordination complexity to walking performance (Clark et al. 2010). Steele and colleagues studied how muscle activation patterns vary with motor impairment in cerebral palsy (Steele et al. 2015). A two-dimensional knee or ankle track observes a consequence of many such processes. The same projected path can arise through different combinations of joint movement, posture, camera orientation, and assistance. A person can also repeat a compensatory movement quite consistently. These considerations motivate a test of visible dynamics while leaving the underlying physiology open.

The myopathic category illustrates the difficulty of interpreting pooled errors. A forecaster might track the legs accurately while missing an important compensation in the trunk. Our loss weights the two legs equally and subtracts the position of the pelvis. Both choices define what the experiment can detect. The videos have no accompanying measurements of force, validated foot contact, or muscle activity, and we have no synchronized clinical examinations. We retain the published gait annotations to describe where a model was tested.

#### Forecasting and gait detection.

Repeating the last pose is an established reference in human-motion forecasting (Martinez et al. 2017). Skeleton-based self-supervision has also been applied directly to gait abnormality detection (Duan et al. 2024). A classifier trained to assign gait labels answers a different question from the normal-only transition we study here. In earlier experiments on this archive, a learned posture transition improved normal-source forecasts, while a two-sided forecast-error score yielded within-fold AUROC 0.462 against 0.811 for low realized movement. A nonlinear predictor trained with anatomical or motion-balanced masking did not improve on uniform masking. These development results motivated a closer look at how much the model moves each forecast. They also mean that subsequent work on GAVD is exploratory.

Combining predictions using their past errors has a long history (Bates and Granger 1969). An equal average is a demanding comparator because estimating extra weights from limited data can introduce error (Smith and Wallis 2009). Our contribution lies in applying this comparison to observed gait transitions, on common future landmarks, with entire recording groups withheld. We examine the weight that works on normal development recordings, the weight that recent movement suggests for one test window, and a fixed half step that requires neither estimate.

# Cohort and Observation Protocol

#### Which observations enter the study?

GAVD contains clinician-annotated gait sequences drawn from publicly available video (Ranjan et al. 2025). We counted one row per distinct sequence in the pinned per-condition annotation files. The local catalogue contains 1,874 sequences from 348 upload identifiers across 12 categories. Originals were decodable for 1,820 sequences. A separate preparation of these videos had reviewed the annotated person and produced usable pose tracks with measured clocks for 1,601 sequences. We checked the recording, annotation, model, and cache identities before reusing those tracks. Of these, 1,455 sequences contained at least one window that passed our recording-time and landmark requirements. Removing overlapping native-frame intervals left 1,376 sequences, 315 uploads, and 4,458 windows.

| Annotation       | Catalogue | Retained | Groups |
|:-----------------|----------:|---------:|-------:|
| Normal           |       291 |      180 |     26 |
| Parkinson’s      |        47 |       34 |      9 |
| Stroke           |        76 |       58 |     16 |
| Cerebral palsy   |        64 |       50 |     10 |
| Myopathic        |       188 |      147 |     19 |
| Five annotations |       666 |      469 |     78 |
| All twelve       |     1,874 |    1,376 |    275 |

Coverage begins with all annotated sequences. Retained sequences supply at least one supported, nonoverlapping window. A group joins related uploads for fitting and evaluation. Some groups contribute to several annotation rows. {#tab:coverage}

The five focal annotations include every normal sequence in the catalogue (Table <a href="#tab:coverage" data-reference-type="ref" data-reference="tab:coverage">1</a>). Seven further categories broaden the test to exercise, pregnancy, prosthetic use, antalgic and inebriated walking, stylized gait, and a general abnormal-gait annotation. We preserve their individual meanings. In particular, exercise videos contribute evidence about a movement context without implying disease. Differences between groups can reflect how examples were recorded or selected as well as how people moved.

#### Preventing repeated footage from crossing folds.

We joined upload identifiers transitively when they referred to known common recordings, had byte-identical files, or belonged to a visually related recording series. The resulting 275 groups are the units of assignment and uncertainty estimation. We kept every group in one of five folds and distributed normal-bearing groups across folds before fitting. Six groups spanned multiple non-normal annotation categories. No retained normal group contained another annotation. Compared with the earlier full-frame study, 397 sequences and 86 uploads recur. Seventy-four of the current groups connect to an earlier upload, leaving 201 groups absent from that study. All belong to the same GAVD resource. Different upload or group identifiers do not establish different patient identities.

#### From video frames to forecast targets.

For each native frame, the extraction pipeline uses the annotation box to crop the person with a 5% margin and maps the BlazePose coordinates back into the original image. It records landmark confidence, native frame number, and presentation time. The source annotation uses one-based frames. The decoder uses zero-based indices. These boxes supply localization that an autonomous system would need to estimate. A discarded observation retains its place in time. We split gaps in the native sequence before selecting the nearest measured frames on a nominal 10 Hz grid. We required distinct frame samples within 50 ms of their scheduled times and used no interpolated future targets.

The observation has sixteen landmarks, including shoulders, elbows, wrists, hips, and both legs. Each frame is centered at the midpoint of the hips and divided by the median projected torso length over usable past frames. A missing pelvic reference invalidates that frame. We require a landmark confidence of at least 0.5 and at least 70% visibility in both the observed and future blocks. Each leg must also have at least four evaluable landmark-time pairs over the first four future samples and eight over all eight. The targets are the two image coordinates of each knee, ankle, heel, and forefoot landmark. A future coordinate is scored only when its joint has a past anchor and is observed at that future time. This last condition selects evaluable futures and may favor easier recordings. A predictor never receives future coordinates or their visibility.

Candidate windows contain sixteen past samples and eight future samples. We retain intervals in order of earliest finishing native frame across every sequence in an upload, skipping intervals that overlap an earlier selection. This yields disjoint source intervals even where two annotated sequences share footage. The prediction at the final origin covers the next eight samples, nominally 0.1 through 0.8 seconds. The reported error averages the entire designated interval, including its intermediate samples.

# Testing Which Part of the Past Matters

#### A directional test with a fitted control.

In the five focal categories we fit ridge regressions to predict displacement from the latest observed position of each target. Every learned arm uses the same regularization setting, the same normal training groups, and identical future targets. The first arm receives the latest position, its age, a visibility indicator, and the number of observations for each joint over the final six past samples. The unsigned arm also receives the absolute horizontal and vertical slopes of each joint over those samples. We estimate each slope by fitting a line through its observed coordinates at their measured times. Fewer than two observations give zero slope and a corresponding support count. The signed arm adds the signed horizontal and vertical slopes. Because both arms retain the component magnitudes, their difference tests the incremental predictive value of direction under this representation.

For the perturbation test, we use the fitted signed model and reverse all its signed slopes at evaluation. Posture, magnitudes, availability, and target cells stay fixed. Reversal could create a combination of posture and movement that occurs infrequently in real walking. We therefore pair its result with the separately fitted unsigned model. Each outer training set contains only normal groups outside the test fold. We standardize features using training observations and use the historical ridge penalty of 10 throughout. Fits give equal total weight to each recording group, then to its sequences, then to their windows. Mean squared coordinate error gives equal weight to each leg over its supported targets. The directional analysis averages windows within sequence and sequences within group.

<figure id="fig:direction" data-latex-placement="t">
<img src="figures/direction.svg" alt="Study results, described in the caption below." />
<figcaption>Two ways to test direction produce different answers in the same 26 normal groups. Each dot is one group’s error difference and the diamond is their mean. A positive difference favors the fitted signed model. The upper row reverses signs at inference. The lower row compares a model fitted without signs.</figcaption>
</figure>

#### Responding to direction and forecasting from it.

On held-out normal groups, eight-sample errors multiplied by 1,000 were 114.33 for persistence, 69.40 for posture with observation information, 72.20 for the unsigned model, and 72.36 for the signed model. Reversing the signed inputs raised its error to 120.55. The mean reversal cost was 48.19, with a paired 95% interval of \[31.73, 67.24\]. Twenty-two of 26 groups had higher error after reversal. Yet the gain from fitting with direction was $`-0.15`$ \[$`-4.69`$, 4.21\], and 15 of 26 groups improved (Figure <a href="#fig:direction" data-reference-type="ref" data-reference="fig:direction">1</a>). Over the first four future samples the corresponding gain was $`-0.48`$ \[$`-5.92`$, 4.26\]. The intervals come from 10,000 paired draws of held-out recording groups, conditional on the fitted models. They leave room for a modest benefit or cost. The signed design also changes effective ridge shrinkage because signed and absolute slopes can be correlated. In a post hoc check we removed the component of the signed features linearly explained by the unsigned features, estimating the projection on training normals alone. The signed model then had higher normal-group error than the unsigned model by 9.54 \[1.99, 18.62\]. The choice of parameterization matters. The experiment establishes sensitivity to the sign intervention. It gives little evidence that adding this feature improves forecasting beyond a refitted magnitude control.

# How Far Does the Learned Transition Travel?

#### Transfer across recording contexts.

We tested a simpler posture transition on all twelve annotations. Its inputs are the latest observed leg positions and flags indicating whether each position is known. Unlike the directional experiment, it omits observation ages and recent counts. We fit it on normal training groups in each outer fold. We average errors within sequence, then within upload, and finally give each related recording group equal weight. This hierarchy prevents an upload with many annotated walks from dominating a related series. Panel-specific averages use only the sequences in that panel. A group can consequently contribute to more than one panel. All differences below use squared projected torso lengths multiplied by 1,000 for readability.

<figure id="fig:contexts" data-latex-placement="t">
<img src="figures/contexts.svg" alt="Study results, described in the caption below." />
<figcaption>The gain from a normal-trained posture model changes with the evaluation population. Parentheses show recording groups. Points are group means and lines are paired percentile intervals. The bottom row restricts the comparison to groups absent from the earlier full-frame cohort. Panels overlap.</figcaption>
</figure>

On 26 held-out normal groups, mean error fell from 114.33 under persistence to 61.71 under the learned transition. Twenty-five groups improved. The paired gain was 52.61 \[35.13, 72.94\], a 46.0% reduction. On 52 groups with the four focal non-normal annotations the corresponding gain was $`-9.67`$ \[$`-30.35`$, 4.72\]. On 202 groups from seven further contexts it was $`-9.89`$ \[$`-17.83`$, $`-2.15`$\]. Restricting evaluation to the 201 groups absent from the earlier cohort gave $`-9.75`$ \[$`-17.57`$, $`-1.88`$\] (Figure <a href="#fig:contexts" data-reference-type="ref" data-reference="fig:contexts">2</a>). The result depends strongly on the mixture of contexts. Exercise alone gave $`-33.22`$ \[$`-47.95`$, $`-18.85`$\] across 90 groups. Removing exercise gave a gain of 8.86 \[2.54, 14.95\] across 112 groups. These are post hoc contrasts. The 201-group estimate uses forecasts from the expanded cross-validation, which excludes each test group from its own fit. It does not evaluate a model frozen on the earlier archive.

Camera direction offers a concrete competing explanation. Front and back views project forward movement differently from side views. In a post hoc sensitivity analysis, we retained only sequences with a single canonical front, back, left, or right view. We computed each view’s mean group gain and assigned each view one quarter of the total weight. We resampled whole groups across their observed views. This gave gains of 47.32 \[33.77, 62.21\] for normal annotations, $`-16.70`$ \[$`-75.69`$, 15.05\] for the four focal conditions, and $`-7.02`$ \[$`-14.75`$, 0.43\] for seven further contexts. In that last panel 200 groups remained. Its interval now includes zero. Part of the interpretation thus depends on the view distribution chosen for evaluation. The analysis leaves differences in camera distance, task, assistance, and severity within each view unresolved.

#### Can the observed past tell us how far to move?

The transport results motivated a follow-up in which the posture model proposes a displacement $`d`$. Let $`a`$ be the most recent position of a joint. A forecast with weight $`w`$ takes the form $`a+w d`$. At $`w=0`$ it holds position. At $`w=1`$ it takes the full learned step. Every intermediate value keeps the direction while changing the size of the displacement. We compare three fixed weights (0, one half, and 1) with a weight learned on separate normal groups and one estimated from the past of each evaluation window.

We divide each window into three consecutive blocks of eight samples. The first two blocks are available at decision time. We train the posture model to forecast the third block from the latest supported anchors in the second. This shorter anchor history removes one window with insufficient bilateral target support and changes the fitted model. All methods in this comparison use the same 4,457 windows. To estimate the local weight, we apply the same posture model to the first block and assess its predictions against the already observed second block. The torso scale uses both past blocks. This first prediction is a retrospective check available at the final decision time. It does not simulate a decision made eight samples earlier.

Let $`u`$ denote the observed displacement in this check and $`d`$ the displacement proposed at that earlier origin. With the same weights for available coordinates and legs as in the forecast loss, the best local multiplier is
``` math
\begin{equation}
 w_{\rm past}=\min\{1,\max\{0,\langle d,u\rangle/\langle d,d\rangle\}\}.
\end{equation}
```
We use $`w=0.5`$ when the check has fewer than eight supported joint-time cells on either leg or the mean squared predicted displacement is at most $`10^{-12}`$. We then reuse $`w_{\rm past}`$ when predicting the third block. As a stronger constant comparator, we estimate one multiplier for each outer training set on predictions from three inner folds of normal groups. The fitted constants ranged from 0.85 to 0.92. The outer test group never participates in that estimate. We fixed the adaptive procedure, its comparisons, and the primary seven-context endpoint after seeing the first transport result and before computing the mixture results. They remain exploratory comparisons on the same archive.

<div class="table*">

| Evaluation context | Groups | Hold pose | Full step | Half step | Normal-fitted | Past-window |
|:---|---:|---:|---:|---:|---:|---:|
| Normal | 26 | 114.33 | 62.64 | 72.32 | 62.20 | 68.43 |
| Four focal conditions | 52 | 53.35 | 63.67 | 50.50 | 59.20 | 51.41 |
| Seven further contexts | 202 | 67.07 | 79.91 | 56.59 | 71.06 | 56.97 |
| Six contexts excluding exercise | 112 | 60.21 | 54.96 | 45.97 | 50.89 | 46.30 |
| All observations | 275 | 69.18 | 75.79 | 57.22 | 68.47 | 57.25 |

</div>

#### A smaller step travels better in the wider catalogue.

Across the seven further contexts, holding the pose gave error 67.07, taking the full step gave 79.91, and taking a half step gave 56.59 (Table <a href="#tab:mixture" data-reference-type="ref" data-reference="tab:mixture">[tab:mixture]</a>). The half step improved on persistence in 146 of 202 groups, with mean gain 10.48 \[7.26, 13.91\]. Relative to the full transition its gain was 23.32 \[17.97, 28.94\]. The simple rule also improved on the normal-fitted weight by 14.47 \[10.81, 18.34\]. We calculated these secondary paired intervals after inspecting the primary comparison. Across the four focal conditions, 40 of 52 groups improved on persistence, but the mean gain of 2.84 \[$`-6.83`$, 9.92\] had appreciable uncertainty. In normal groups the half step had higher error than the full step. The preferable displacement depends on which recordings a model will encounter.

The extra computation needed to estimate a local weight did little to improve the mean forecast. In the seven-context panel its mean weight was 0.435. On a group-weighted basis, it selected zero in 15.2% of windows, one in 13.9%, and used the fallback in 0.94%. Its gain over the fixed half step was $`-0.38`$ \[$`-2.25`$, 1.49\], with 101 of 202 groups improving. Excluding exercise, the most numerous task-specific group of uploads in this comparison, left a gain of $`-0.34`$ \[$`-2.52`$, 1.64\] on 112 groups. These estimates do not establish equivalence. The interval permits both a modest benefit and a modest cost. Against the normal-fitted constant the adaptive rule gained 14.09, indicating that either form of damping was a stronger comparator than the larger weight learned on normal recordings.

#### Why can a half step help?

For two predictions $`p_0`$ and $`p_1`$ and a common observed future $`y`$, the squared loss of their midpoint satisfies
``` math
\begin{align}
\left\|y-\tfrac{p_0+p_1}{2}\right\|^2
={}&\tfrac12\|y-p_0\|^2+\tfrac12\|y-p_1\|^2\\
 &-\tfrac14\|p_0-p_1\|^2.\nonumber
\end{align}
```
The same identity holds after our common weighted averaging. In the seven-context panel the last term reduces the average of the two component losses by 16.90. That reduction exceeds half their error difference, so the midpoint beats both endpoints. This numerical account explains the observed improvement without requiring a new physiological mechanism. It gives no assurance that one half is the optimal weight for a new population, horizon, or sensor. It does provide a cheap comparator for a model that claims to adapt its transitions to individual patients.

# A Ranking Can Travel Without Its Cutoff

#### A separate test of decision transfer.

We examined what a movement score would do at a fixed operating point in the independently collected KOA-PD-NM dataset (Kour et al. 2020). This analysis uses archived full-frame measurements from the earlier study for both GAVD and KOA-PD-NM. Its 29 normal GAVD uploads differ from the 26 boxed-pose normal groups used above. We did not apply the newly fitted transition model to external participants. The external archive has 90 eligible coded participants contributing 168 recordings and 773 windows. It includes 27 participants annotated normal, 49 with osteoarthritis, and 14 with Parkinson’s disease. Some participants contribute multiple recordings, which we combine before calculating ranks or flag rates.

Within each earlier window we measured the average observed change in distal joint position between successive past samples per second. Each leg has equal weight. Smaller values receive higher abnormality scores. The retrospective comparator measures realized future movement through the squared error of holding the last pose. We fixed a rule that marks values strictly below the third-smallest normal GAVD value. This supplies an illustrative low tail with just two of the 29 development uploads below it. Related uploads and substantial recording differences limit any expectation of a fixed false-flag rate elsewhere. The prefix score uses only the past within each window, although the recording summary requires multiple windows.

<figure id="fig:threshold" data-latex-placement="t">
<img src="figures/threshold.svg" alt="Study results, described in the caption below." />
<figcaption>The external distributions of measured past movement all lie above the GAVD cutoff (dashed line). Each curve gives the fraction of recordings or coded participants at or below a given movement value. Differences within the external population still permit a nontrivial ranking. The curves use the earlier full-frame measurement pipeline.</figcaption>
</figure>

External AUROC was 0.779 for low prefix movement and 0.762 for low realized movement. Here AUROC is the probability that a randomly chosen participant with either condition receives a higher score than a randomly chosen normal participant, with half credit for a tie. Their paired difference was 0.016 \[$`-0.089`$, 0.117\] under 5,000 draws resampling participants within each annotation. The absolute operating point told a different story. The GAVD cutoff was 0.548 projected torso lengths per second. The lowest external participant value was 1.334. It flagged 0/27 normal participants, 0/49 participants with osteoarthritis, and 0/14 with Parkinson’s disease (Figure <a href="#fig:threshold" data-reference-type="ref" data-reference="fig:threshold">3</a>). Conditional two-sided exact 95% intervals for these three flag rates are \[0, 0.128\], \[0, 0.073\], and \[0, 0.232\]. The future-movement cutoff of 0.0273 squared torso lengths also flagged nobody. Neither original threshold captured an external case. The interval for normal participants is wide enough to include 10%.

A sensitivity analysis joined the 29 GAVD uploads using the expanded recording-relation map. Three uploads belonged to the same series. Averaging within the resulting 27 groups before taking the third-smallest value moved the prefix cutoff to 0.891, still below every external participant. The analogous future-movement cutoff increased to 0.0367 and flagged two participants with Parkinson’s disease. An absolute threshold is thus sensitive both to how calibration units are defined and to how the target population was observed. Neither procedure establishes a clinical action threshold.

# Implications for Medical World Models

Our results suggest a practical sequence of tests for a movement observation model. First, ask whether a supposedly informative part of the patient’s history improves a forecast against a refitted model with comparable information. A sign reversal can reveal dependence even when the feature adds little measured predictive value. Second, test the amount of change predicted by the model outside the training context. A learned step can work well on typical walking while a smaller step gives a better forecast for recordings where the motion differs. Third, test the operating point wherever a score would be used. An external ranking cannot tell a clinician what a fixed cutoff will do there.

Several limitations shape the interpretation. The normal reference spans only 26 recording groups. Across the clinical categories, the largest number of retained sequences comes from myopathic gait, yet those 147 sequences belong to only 19 groups. More disjoint windows improve coverage of a walk without resolving unknown patient identity, disease severity, medication state, or site. Category comparisons are descriptive, with no multiplicity adjustment. The bootstrap keeps training fits and fold assignments fixed. It cannot quantify how a different set of training patients would change the model. A separate external analysis reuses previously inspected scores and validates neither the new displacement model nor a proposed medical decision.

Forty-two selected windows from one upload overlap another annotation with a different label. Excluding all 42 left the normal training data unchanged. The full transition still lost 9.85 \[2.08, 17.77\] against persistence in the seven-context panel, while the half step gained 10.54 \[7.34, 13.97\] in its matched eight-sample-origin comparison. The corresponding gains before exclusion were $`-9.89`$ and 10.48. This sensitivity avoids assigning a clinical meaning to ambiguous footage.

The immediate validation target is therefore concrete. A prospective study could fix the present observation protocol and forecasts before collection, enroll independently identified walkers at a new site, and record the same walks from multiple views with synchronized foot contacts and clinical assessments. Recording both predictions for each walk would let investigators test whether displacement shrinkage still helps within patient and viewing condition. Longitudinal visits with documented interventions would be needed to study progression or treatment. GAVD supplies broad evidence about observable motion and the limits of transferring a normal-trained forecast. The distinction matters whenever a medical world model will use short-term movement to represent patient state.

# Acknowledgments

OpenAI Codex assisted with experimental design, code implementation, evidence checks, figure preparation, and manuscript drafting. Anthropic Claude provided a separate critique of the experimental interpretation and writing. All reported numerical results come from the specified data analyses.

# References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bates1969" class="csl-entry">

Bates, J. M., and C. W. J. Granger. 1969. “The Combination of Forecasts.” *Operational Research Quarterly* 20 (4): 451–68. <https://doi.org/10.1057/jors.1969.103>.

</div>

<div id="ref-clark2010" class="csl-entry">

Clark, David J., Lena H. Ting, Felix E. Zajac, Richard R. Neptune, and Steven A. Kautz. 2010. “Merging of Healthy Motor Modules Predicts Reduced Locomotor Performance and Muscle Coordination Complexity Post-Stroke.” *Journal of Neurophysiology* 103 (2): 844–57. <https://doi.org/10.1152/jn.00825.2009>.

</div>

<div id="ref-duan2024" class="csl-entry">

Duan, Bingzhi, Xiaoyue Wan, and Xu Zhao. 2024. “FSGait: Fine Grained Self-Supervised Gait Abnormality Detection.” *Proceedings of the Asian Conference on Computer Vision (ACCV)*, 2248–64. <https://openaccess.thecvf.com/content/ACCV2024/html/Duan_FSGait_Fine_Grained_Self-Supervised_Gait_Abnormality_Detection_ACCV_2024_paper.html>.

</div>

<div id="ref-kour2020" class="csl-entry">

Kour, Navleen, Sunanda Gupta, and Sakshi Arora. 2020. *Gait Dataset for Knee Osteoarthritis and <span class="nocase">Parkinson’s</span> Disease Analysis with Severity Levels*. Mendeley Data. <https://doi.org/10.17632/44pfnysy89.1>.

</div>

<div id="ref-martinez2017" class="csl-entry">

Martinez, Julieta, Michael J. Black, and Javier Romero. 2017. “On Human Motion Prediction Using Recurrent Neural Networks.” *IEEE Conference on Computer Vision and Pattern Recognition*. <https://arxiv.org/abs/1705.02445>.

</div>

<div id="ref-plotnik2007" class="csl-entry">

Plotnik, Meir, Nir Giladi, and Jeffrey M. Hausdorff. 2007. “A New Measure for Quantifying the Bilateral Coordination of Human Gait: Effects of Aging and <span class="nocase">Parkinson’s</span> Disease.” *Experimental Brain Research* 181 (4): 561–70. <https://doi.org/10.1007/s00221-007-0955-7>.

</div>

<div id="ref-ranjan2025" class="csl-entry">

Ranjan, Rahm, David Ahmedt-Aristizabal, Mohammad Ali Armin, and Juno Kim. 2025. “Computer Vision for Clinical Gait Analysis: A Gait Abnormality Video Dataset.” *IEEE Access*, ahead of print. <https://doi.org/10.1109/ACCESS.2025.3545787>.

</div>

<div id="ref-smith2009" class="csl-entry">

Smith, Jeremy, and Kenneth F. Wallis. 2009. “A Simple Explanation of the Forecast Combination Puzzle.” *Oxford Bulletin of Economics and Statistics* 71 (3): 331–55. <https://doi.org/10.1111/j.1468-0084.2008.00541.x>.

</div>

<div id="ref-steele2015" class="csl-entry">

Steele, Katherine M., Adam Rozumalski, and Michael H. Schwartz. 2015. “Muscle Synergies and Complexity of Neuromuscular Control During Gait in Cerebral Palsy.” *Developmental Medicine and Child Neurology* 57 (12): 1176–82. <https://doi.org/10.1111/dmcn.12826>.

</div>

</div>
