# What enters the recording comparison

An annotated sequence can contain several windows, and one recording can contain several sequences. The sequence count is the number of distinct upload and sequence identifiers represented by scheduled windows. Compilations can contain the same walk. A confirmed copy group contributes one recording score. The exclusion column counts losses at the final all-scenario support check, after media, alignment and window screening.

| Endpoint | Sequences | Windows | Uploads | Recording scores | Resampling groups | Excluded at final check |
| --- | --- | --- | --- | --- | --- | --- |
| focal | 578 | 1832 | 95 | 94 | 80 | 0 |
| broad | 1601 | 5892 | 321 | 317 | 277 | 0 |
| parkinsons | 272 | 636 | 40 | 39 | 37 | 0 |
| stroke | 293 | 942 | 46 | 46 | 44 | 0 |
| cerebral palsy | 293 | 772 | 39 | 39 | 37 | 0 |
| myopathic | 407 | 904 | 57 | 57 | 46 | 0 |

## Sequences with measured movement

A sequence enters these columns when at least one of its windows supplies a finite movement descriptor before imputation. A sequence can contribute to a recording in some scenarios even if it has no measurement in another. These counts describe the observations entering the aggregate. The recording groups remain the units for ranking and uncertainty.

| Endpoint | Scheduled sequences | Measurable in any scenario | Measurable in all eight |
| --- | --- | --- | --- |
| focal | 578 | 566 | 566 |
| broad | 1601 | 1580 | 1580 |
| parkinsons | 272 | 262 | 262 |
| stroke | 293 | 282 | 282 |
| cerebral palsy | 293 | 284 | 284 |
| myopathic | 407 | 398 | 398 |

## Normal roles within each fold

The historical assignment was 16 fitting, five reference and seven test normals. Grouping linked demonstrations and requiring usable observations change the numbers with data. Reference recordings are reserved. Only fitting normals estimate the movement distance or train predictors.

| Fold | Fitting with descriptors | Reference with windows | Test normals with windows |
| --- | --- | --- | --- |
| 0 | 14 | 5 | 8 |
| 1 | 16 | 5 | 5 |
| 2 | 13 | 5 | 10 |
| 3 | 15 | 5 | 6 |

## Missing descriptors and repaired positions

The first percentage measures the share of 16 descriptor dimensions filled by the fitting-normal medians after sequence aggregation. The second measures how many challenged positions contain coordinates after treatment. It counts originally measured positions for clean input. Each mean gives recordings equal weight.

| Treatment | Recording scores | Descriptor imputation | Challenged positions with coordinates |
| --- | --- | --- | --- |
| both_A | 94 | 0.00% | 92.1% |
| both_X | 94 | 0.00% | 92.1% |
| clean | 94 | 0.07% | 84.3% |
| interpolation | 94 | 0.07% | 44.7% |
| own_A | 94 | 0.00% | 92.1% |
| visible | 94 | 0.07% | 0.0% |

## View-matched comparisons

Each row applies the primary ordering rule within one recorded view. The last column uses only folds that contain both classes when some folds have no evaluable pair. The complete four-fold estimate is withheld in those rows.

| View | Normal | Abnormal | Supported folds | Four-fold repair AUROC | Available-fold AUROC |
| --- | --- | --- | --- | --- | --- |
| back | 2 | 4 | 1 | Unavailable | 0.000 |
| front | 3 | 7 | 2 | Unavailable | 0.800 |

## Change in knee excursion and asymmetry

Values are repair minus visible-only in degrees. The first two columns measure change in the interquartile range on the challenged side. The last column measures change in left minus right median knee angle across both sides of the challenge. The means give each recording with a measurable difference equal weight. The full descriptor ledger includes horizontal and vertical ankle excursions in torso lengths.

| Folder | Left knee range | Right knee range | Left minus right median |
| --- | --- | --- | --- |
| normal | 0.861 | 1.094 | -0.266 |
| parkinsons | 3.283 | 3.165 | 1.234 |
| stroke | 0.915 | 1.534 | 0.107 |
| cerebral palsy | 2.326 | 2.124 | -0.055 |
| myopathic | -0.189 | 1.041 | -0.081 |

## How often the simulated gap occurred naturally

Each challenge hides all four joints on one side for eight samples. In the clean fitting-normal inputs, we counted consecutive samples with the same set of missing joint coordinates within a window. A missing pelvis can make multiple normalized coordinates unavailable. A run can end at a window boundary. These counts describe observability and give no measured position for a naturally absent landmark.

| Side | Natural runs | 1–7 samples | 8 samples | 9–32 samples | All four absent | All four for 8 samples |
| --- | --- | --- | --- | --- | --- | --- |
| left | 1862 | 1786 | 5 | 71 | 639 | 3 |
| right | 2073 | 1991 | 11 | 71 | 709 | 5 |

Each fitting recording contributes once across the four folds. [Natural counts by side, footprint and duration](natural_gap_distribution.csv)

## Copy handling and disjoint time intervals

Each difference is the AUROC of anatomical both-leg repair minus visible-only AUROC. Intervals resample recording groups with both methods paired. The first three schedules space windows within each annotation. The last two prevent time overlap even between different annotations from one upload.

| Endpoint | Schedule and copy handling | Difference | 95% lower | 95% upper |
| --- | --- | --- | --- | --- |
| focal | Primary | -0.029 | -0.133 | 0.057 |
| focal | One upload per copy | -0.026 | -0.130 | 0.058 |
| focal | Pool sequence descriptors before scoring | -0.026 | -0.130 | 0.058 |
| focal | Disjoint intervals across annotations | -0.018 | -0.121 | 0.069 |
| focal | Disjoint intervals and one upload per copy | -0.015 | -0.119 | 0.071 |
| broad | Primary | -0.059 | -0.142 | 0.017 |
| broad | One upload per copy | -0.059 | -0.142 | 0.019 |
| broad | Pool sequence descriptors before scoring | -0.059 | -0.142 | 0.018 |
| broad | Disjoint intervals across annotations | -0.058 | -0.140 | 0.019 |
| broad | Disjoint intervals and one upload per copy | -0.057 | -0.140 | 0.019 |

## Influence of individual recording groups

The paired AUROC difference was -0.029. Omitting one group at a time gave differences from -0.050 to -0.007. The largest change followed omission of `recording:diCVwltkV5M`, which gave -0.007. This sensitivity retains the fitted predictors.

All tables above use the primary training draw. [Sequence counts](detection/full/seed_42/sequence_coverage.json) · [Coverage by condition, view and assistance](detection/full/seed_42/coverage.csv) · [Fold and view results](detection/full/seed_42/all_ranking_metrics.csv) · [Descriptor changes](detection/full/seed_42/excursion_asymmetry.csv) · [Influence](detection/full/seed_42/influence.csv)
