# Limits of Cross-Leg Reconstruction for Gait Anomaly Detection

## What disappears when an ankle is hidden?

![What disappears when an ankle is hidden?](01.svg)

The shaded gap hides eight measured samples of a normal step. The dotted path is held back for checking. Breaks outside the shading are naturally missing observations and have no measured answer.

## Which gait sequences contribute evidence?

![Which gait sequences contribute evidence?](02.svg)

The Gait Abnormality in Video Dataset supplies these web sequences. The focal analyses use different window schedules. Each recording contributes one score, including confirmed copies.

## Which joints disappear together?

![Which joints disappear together?](03.svg)

Both grids hide 64 of 128 tokens. Swapping ankle and forefoot rows preserves the count for each joint type and time patch. The eight teal cells move with the mask. The measured trajectories stay in place.

## What does the other leg add?

![What does the other leg add?](04.svg)

The prediction target is four measured samples of a single joint. All models share the pelvis reference and torso scale in video. The comparison measures the benefit of the fitted models.

## One recording receives one score

![One recording receives one score](05.svg)

The fitted distance gives larger values to movement farther from the fitting normals. Each method sees the same eight scenarios, one for each combination of two sides and four gap starts.

## Anatomical masks reduce error on grouped gaps

![Anatomical masks reduce error on grouped gaps](06.svg)

Each dot shows a difference in squared error for one of 28 normal recordings. Against random training, the middle column gives a 7.7% relative reduction (post hoc fixed-fit 95% interval, 6.4% to 9.0%).

## Exchanging the sides of two joints changes the result

![Exchanging the sides of two joints changes the result](07.svg)

With 27 normal recordings, negative values favor exchanged training. Bars give paired 95% intervals for each fixed fit. The last row compares training effects on the two matched sets of gaps.

## Does the repaired recording rank differently?

![Does the repaired recording rank differently?](08.svg)

AUROC means area under the receiver operating characteristic curve. Bars give paired, fixed-fit 95% intervals for 94 focal recordings, 178 laboratory participants or 45 matched pairs. Positive values favor repair.

## How does repair rank the four video groups?

![How does repair rank the four video groups?](09.svg)

Each row compares one annotated group with the same normal recordings. Repair uses both legs. AUROC weights folds by their normal–abnormal pairs. Average precision (AP) depends on prevalence.

## The order of two recordings can reverse

![The order of two recordings can reverse](10.svg)

The two lines follow the same normal and focal recordings. They form the first adverse reversal in fold and ID order. The focal recording ranks higher with visible input and lower after repair. This example was selected after scoring.

## Independent laboratory test on 178 participants

![Independent laboratory test on 178 participants](11.svg)

The new test includes 128 healthy participants and 50 stroke survivors. Both-leg anatomical repair minus visible-only scoring gives −0.006 AUROC (fixed-fit 95% interval, −0.029 to 0.016). Walking speed remains a possible explanation for group differences.
