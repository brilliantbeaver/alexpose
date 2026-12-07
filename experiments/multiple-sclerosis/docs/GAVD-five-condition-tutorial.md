# What can a stick figure tell us about the way someone walks?

## Executive summary

Could a vision algorithm use moving stick figures to recognize abnormal gait? We studied five walking patterns labeled in the Gait Abnormality Video Dataset (GAVD): normal, Parkinson’s, stroke, cerebral palsy, and myopathic gait. Of the 666 walking sequences listed under those labels, 559 from 93 videos had usable footage and enough reliable body points. We divided the source videos into five groups. In each round we trained on four groups and tested on the one we held back, so the models faced recordings they had never seen during training.

We used a Random Forest built on hand-chosen joint-angle measurements as our reference. It scored **33.6%**, while our adapted S-JEPA model scored **25.4%** after practicing how to predict descriptions of hidden body points. These are our main scores, which give each label equal weight and give each source video equal weight within its label. The Random Forest also led when we regrouped the same recordings and ran the five-round comparison two more times.

Both scores were modest. A separate model that used only the software’s confidence in finding body points scored **26.7%**, which suggests that detection quality carried clues about some labels. We can compare how well the methods matched the dataset’s labels on unfamiliar recordings. Finding out whether either method could help identify a condition in a new person would require a study designed around new participants. [Detailed results and limitations](#6-read-the-results-and-see-where-the-models-got-confused)

## Why study walking on video?

When someone walks past us, we can see their knee bend as they lift a foot. If they walk straight toward us, that same bend can be harder to see. We wanted to know which clues about walking would still help when the next video came from a different camera angle or setting.

A person’s pattern of walking is called their **gait**. We were interested in clues such as short, shuffling steps, differences between the left and right sides, and the way several joints move together. GAVD gives us notes about these videos and labels for the walks we studied. We use “normal” and “myopathic” as dataset labels, with the latter referring to a walking pattern associated with muscle problems. We would need other measurements to evaluate a person’s muscle strength or check a diagnosis. [GAVD inventory and label guide](../../../data/gavd/README.md)

We compared two ways to read the same moving stick figures. One measures features such as how much a knee angle changes. The other learns by looking at a partly covered stick figure and predicting a description of the hidden parts. We also tested whether a model could pick up clues about the labels from how clearly the software found the body points.

## 1. Find the walk inside the video

We start with the source video, which is the whole recording. Each picture in it is a **frame**, and a **sequence** is a stretch of frames that the annotators marked as a walk. One recording can supply several sequences. Keeping the source ID with each sequence helps us find the right frames and later test the models on unfamiliar recordings.

We find each sequence in its own CSV table. Each row gives us a frame number, video ID, walking label, camera view, and a box around the person the annotators chose. One example is a right-side view of a walk labeled normal in video `3KnFt8bH3tE`. The table lists frames 16 through 111, which gives us 96 pictures when we count both ends. The video reader starts counting at zero, so we subtract one when reading the file and use positions 15 through 110. [The example sequence table](../../../data/gavd/normal/cljo2wwu7001a3n6ljmqm39l6.csv)

### How many walks made it into the study?

We counted every sequence listed under the five labels before checking whether we could use the matching footage. The expected counts of 60 for cerebral palsy and 183 for myopathic gait turned out to match the numbers of complete clips. We found more entries in both annotation folders and kept them in the inventory so we could account for every sequence. The last two columns show how many walks and recordings passed all our checks. [Original counts](../artifacts/gavd5/cohort_counts.csv) · [Decisions for individual walks](../artifacts/gavd5/poses_index.csv)

| Dataset label | Sequences listed | Complete clips verified | Passed initial video review | Sequences used | Source videos used |
| --- | ---: | ---: | ---: | ---: | ---: |
| Normal | 291 | 291 | 287 | 216 | 30 |
| Parkinson’s | 47 | 47 | 47 | 46 | 11 |
| Stroke | 76 | 75 | 75 | 62 | 16 |
| Cerebral palsy | 64 | 60 | 60 | 55 | 9 |
| Myopathic | 188 | 183 | 183 | 180 | 27 |
| **Total** | **666** | **656** | **652** | **559** | **93** |

![The number of listed sequences and the number that passed the initial video review, shown for each label.](gavd5-figures/cohort.svg)

We could not retrieve three videos, which accounted for nine sequences, and one recording ended before the requested sequence did. Four clips labeled normal showed a map or a distant street scene where the annotation described a walker. We also excluded 11 stroke sequences from two videos because the scene cut away or tracking moved to another person. Of the 641 sequences left, 82 had too few usable poses, including 71 labeled normal. Some kinds of footage may be easier to track than others, so these exclusions shape which walks our scores describe. [Video review](../../../data/videos-gavd/README.md) · [Checks for cuts and changes of person](../../aaai-worldmodels/docs/source_exclusions.json)

## 2. Turn the walker into a moving stick figure

We use a **pose estimator** to find 33 body points, including the shoulders, hips, knees, and ankles. It also gives each point a confidence score. We sample about ten pictures per second and save each picture’s time in the source video. For the 96-picture example, we sampled 32 pictures, and all 32 passed our checks.

To check that we have the intended walker, we adjust the annotation box to the size of the downloaded picture and look for the midpoint between the hips inside it. We discard a pose if the hips are hard to find, the image proportions differ too much, or the midpoint lies outside the box. A box can contain more than one person, which is why we also checked for scene cuts and tracking switches.

We center each figure at the midpoint of the hips and use the distance from there to the midpoint of the shoulders as a ruler. That lets us compare figures that take up different amounts of space on screen. We count a picture as usable when both hips and shoulders have confidence scores of at least 0.5, the torso is large enough to measure, and at least six of twelve main body points are reliable. We use a walk in the model comparison if it has at least eight usable pictures. [Pose checks and saved detections](../artifacts/gavd5/poses_provenance.json)

![Examples of the body points and connecting lines measured in the five groups.](gavd5-figures/poses.svg)

We reused saved body points after checking that they came from the same source videos, frames, and pose model. We also read three pictures per group directly from the videos and ran the pose estimator again. The new and saved results gave the same decision on all 15 pictures about whether the hip midpoint was inside the box. To measure how accurately the software places individual knees or ankles, we would need to compare its estimates with points marked by people. [Fresh picture checks](../artifacts/gavd5/poses_spot_replay.json)

### Fit walks of different lengths into the same number of pictures

We gave both methods 16 equally spaced time marks between the first and last sampled pictures of each sequence and chose the closest picture to each mark. Short clips sometimes supplied the same picture twice, and some selected pictures still had missing points. We gave the network a confidence score of zero for a missing point and measured joint angles only when we had the three points that define them.

We use five marks in the diagram to show what changes when the clips differ in length. The halfway mark is one second into a two-second clip and two seconds into a four-second clip. We preserve the order of the movement this way, although the time between marks varies from clip to clip. That makes it harder for the models to tell how quickly someone took their steps. [Saved timing and coverage for each sequence](../artifacts/gavd5/models/sampling.csv)

![Five time marks for a two-second clip and a four-second clip. The halfway marks line up, even though one falls at one second and the other at two seconds.](gavd5-explanations/sampling-time.svg)

## 3. Give each source video a turn in the test

One source video gave us 48 walks that passed our checks, and some walks from the same source shared frames. If we shuffled walks individually, a model could train on part of a recording and get credit for recognizing a nearly identical clip. We grouped whole source videos into five **folds** with a similar mix of labels, so all walks from a recording stayed together. [Source groups](../artifacts/gavd5/folds.csv) · [Walks that shared frames](../artifacts/gavd5/cohort_overlaps.json)

![Each of the five source groups takes a turn in the test while the other four groups supply training examples.](gavd5-figures/folds.svg)

In the first round, we trained on four groups and tested on group 1. We started with fresh models for the next round, trained on groups 1, 3, 4, and 5, and tested on group 2. By the end, every walk had a prediction from a model that had never trained on its source video. We chose how long to train before seeing the test scores. Because we group by YouTube video ID, the same person could still appear in training and testing through separate uploads.

## 4. Teach the models to read the stick figures

### Measure how the joints bend

To measure a knee angle, we draw one line from the knee to the hip and another from the knee to the ankle. We summarize how the angles at the shoulders, elbows, hips, and knees change across the selected pictures and how different the left and right sides look. We make these measurements in a flat image, so the same bend can look different from another camera angle.

We feed those measurements to a **Random Forest**, which learns many small sets of rules called decision trees. One tree might first sort the walks by how much the knee angle changes and then use a shoulder angle to split one group again. Our forest combines the predictions of 200 trees to choose a label.

### Practice on partly hidden movement

If you cover the ankle in a drawing, you can still use the hip and knee to guess where the rest of the leg might be. We give our network a related exercise. We split the 16 pictures into four blocks of four and call the information for one body point in one block a **token**. That gives us 132 tokens per walk. We hide some tokens, a step called **masking**. We might cover part of a leg for one block, then hide a different part of the walk the next time.

![Examples of which body points are visible or hidden in each block of time.](gavd5-figures/mask.svg)

We give the full set of tokens to a **teacher** network, which turns them into a numerical description. A **student** sees a partly hidden version and tries to predict the teacher’s description of the hidden parts. The teacher’s settings gradually follow the student’s as it learns. We call this method **S-JEPA**, short for Skeleton Joint-Embedding Predictive Architecture. We wanted to see whether a description learned through this exercise could help us classify a walk.

![The student uses the visible parts of the walk to predict the teacher's description of the hidden parts.](gavd5-figures/teacher.svg)

We first train the student for four passes through the normal-labeled training walks, then for six more passes through training walks from all five labels. In the second stage, we also ask it to give similar descriptions to slightly rotated or shifted versions of a walk while keeping the descriptions of different walks varied. We used the normal label to choose the walks for the first stage. The teacher supplied the answers for the hidden-part exercises in both stages.

![Hidden-feature prediction loss over four passes through the normal-labeled training walks in each round.](gavd5-figures/training.svg)

We train a small **classifier** to read the network’s descriptions and choose one of the five labels. We do this at three points in the experiment: before the network practices, after practice on normal walks, and after practice on all five labels. The first classifier gives us a reference because it can sometimes pick up patterns even before the network learns from the hidden-part exercise. During practice, each selected walk gets one turn per pass. When we train the classifiers to choose labels, we give the five labels equal weight and give each video equal weight within its label.

We make a map of the network’s descriptions by keeping just two directions of variation. We choose the directions using training walks, then place the test walks on the same map. Nearby dots look similar along those two directions, but they can differ in ways the map leaves out. We use the held-out predictions to measure how well the model recognizes the labels. [Model settings and training record](../artifacts/gavd5/models/run.json)

![A map of the network's descriptions, with training walks and test walks shown on the same two axes.](gavd5-figures/projection.svg)

## 5. Count correct answers without letting one video dominate

We report **sequence accuracy**, the share of walks whose predicted labels match the dataset. It helps us count correct answers, although a model could get 216 of 559 walks right, or 38.6%, by guessing normal every time. It would miss every walk in the other four groups, and a video with many clips would still count more than a video with one.

We wanted all five labels to matter equally and each source video to count equally within its label. Imagine that one video has ten walks and the model gets all ten right, while a second video under the same label has one walk and the model gets it wrong. Counting walks gives ten out of eleven, or about 91%. Giving both videos equal weight gives us the average of 100% and 0%, which is 50% for that label.

![Video A scores 100% and Video B scores 0%. Their average is 50% for this label. The main score averages the five label scores.](gavd5-explanations/averaging-scores.svg)

We repeat that calculation for each label and average the five label scores. We call the result **source-balanced macro recall**. Here, *recall* is the share of walks under a label that the model gets right, and *macro* means we give the five label scores equal weight.

## 6. Read the results and see where the models got confused

Alongside the two methods, we tested a rule that always guesses the most common label in training and a forest that uses only confidence scores to check for clues about visibility. For the second check, we averaged each body point’s confidence across the 16 pictures and counted missing or unreliable points as zero. By leaving out where the points were and how they moved, we could see what was predictable from detection quality alone. [Saved scores for all six methods](../artifacts/gavd5/models/metrics.csv)

| Method tested on unfamiliar videos | Sequence accuracy | Main score |
| --- | ---: | ---: |
| Guess the most common training label | 38.6% | 20.0% |
| Random forest using confidence scores | 39.4% | 26.7% |
| Random forest using angle measurements | **42.2%** | **33.6%** |
| Classifier using the network before practice | 31.5% | 30.0% |
| Classifier using the network after practice on normal walks | 30.9% | 29.2% |
| Classifier using the network after both stages | 30.4% | 25.4% |

![Source-balanced macro recall for all six methods. Whiskers show the 95% bootstrap intervals for the angle forest and adapted S-JEPA.](gavd5-figures/comparison.svg)

The angle-based forest had the highest main score at **33.6%**, an **8.2 percentage point** lead over adapted S-JEPA, though it matched the labels of fewer than half the walks. Among the three S-JEPA stages, our classifier scored highest with the network before practice. That gives us a reason to test what the hidden-part exercise actually taught the network. We also found that confidence alone beat the most-common-label rule on the main score. For example, if videos under one label show more side views, the software might find certain points more easily in that group. The experiment leaves open where the confidence clues came from and how much our other models used them.

When we tested the 96-picture example in group 4, the angle forest predicted normal, which matched the dataset. Adapted S-JEPA predicted cerebral palsy, and the confidence-only forest predicted stroke. We use a **confusion matrix** to see which disagreements recur. Find the row for the dataset label, then read across to the column for the predicted label. The angle forest got 14 of the 55 cerebral palsy walks right and called 19 normal. Adapted S-JEPA got 10 right and called 16 normal. Each count represents a walk, so one source can contribute several walks to the same grid. [Predictions by walk](../artifacts/gavd5/models/predictions.csv) · [Complete counts of label matches and mistakes](../artifacts/gavd5/models/confusion.csv)

![Grids showing which labels the angle forest and the network after both stages predicted for the walks in each dataset group.](gavd5-figures/confusion.svg)

## 7. See how much the result changes when videos are regrouped

We wanted to know how much the forest’s lead depended on which recordings contributed to the score. Within each label, we drew source IDs from the test videos to make 2,000 new lists. Think of drawing a slip from a hat, writing down the ID, and returning the slip before drawing again. A video can appear more than once or be absent from a list. Whenever it came up, we used both models’ saved predictions for it. We call this a **paired bootstrap** because both models are scored on the same draws.

We calculated the forest’s lead for each list. The middle 95% of those gaps ran from **0.5 to 15.6 percentage points**, with the lower end close to a tie. The range describes how the result changed when we changed the mix of videos and kept the predictions fixed. To understand what could happen after retraining or testing on other people and cameras, we need additional evidence. [Intervals calculated from the paired draws](../artifacts/gavd5/models/intervals.csv)

We also regrouped the recordings to see what would happen if the models trained on different examples. We reshuffled the source videos twice and trained fresh models for all five rounds each time. The angle forest led by **8.3 points** in the first repeat (37.3% versus 29.0%) and by **9.3 points** in the second (34.1% versus 24.7%). We saw the same ordering in all three splits of these 93 recordings. To see whether that lead carries over to videos from somewhere else, we would test the methods on an independently collected set. [Scores for all three splits](../artifacts/gavd5/robustness/summary.csv)

## 8. Plan the next experiments

In this study, our angle measurements worked better than the description learned by this version of S-JEPA. Given the modest scores and the clues in detection confidence, we want to understand what the models are using before we try to improve their scores. We would start with the questions below.

| What the current study leaves open | What to test next |
| --- | --- |
| Detection confidence helped predict the labels, and many walks were dropped when body points were hard to track. **How much does the camera view affect the answer?** | We would start by comparing camera views and pose failures within each label, including excluded clips where the footage is available. Then compare the models on a set with a similar mix of views for each label. If we film new walks, we can record the same walk from two angles and check how often the prediction changes. |
| In 49 of the 559 sequences, the 16 chosen positions contained fewer than eight different usable pictures. **Would keeping the original timing and more of the movement help?** | We would compare the current input with short stretches of video that all cover the same amount of real time. We would give both methods the same stretches and combine their predictions into one answer per walk, keeping all stretches from a source video together. |
| The last stage changed the mix of training walks, added more practice and introduced the exercise with rotated and shifted copies. **How much did each change affect the label scores?** | We would change one part of the exercise at a time. For example, we could give two copies of the network the same walks and number of passes, then add the exercise with rotated and shifted views to one copy. We would test both copies, the angle forest, and the network before practice on the same videos. |
| The study separated video IDs, and the same person could be in more than one video. **Do the results carry over to new people and places?** | With permission, we would collect or identify recordings we can group by person and site, then reserve people and a site for testing. If we want to study strength or step length, we would also measure those directly. |

To design one of these experiments, write down what you would keep the same, what you would change, and what result would make you reconsider your explanation. If the same walk often gets different labels from two camera angles, for example, we would have a clear reason to test ways of making the model less sensitive to where the camera is placed. [Timing evidence](../artifacts/gavd5/models/sampling.csv) · [Full study record](../artifacts/gavd5/study.json)

## Explore the seven notebook lessons

We saved the code, explanations, and results in seven notebooks. You can read the saved outputs in order and use these activities to connect each notebook to the study.

| Lesson | Something to look for |
| --- | --- |
| [00 · Find the walks](../00_overview_and_video_gallery.ipynb) | Find a group with more annotation tables than complete clips and trace where the difference comes from. |
| [01 · Extract a pose](../01_pose_extraction_from_raw_video.ipynb) | Find the hip points. Follow what the program does when it has too little confidence in one of them. |
| [02 · Build tokens and masks](../02_anatomical_mask_and_tokenization.ipynb) | Pick one body point and follow which blocks of time the program hides. |
| [03 · Practice on normal walks](../03_sjepa_model_and_pretrain_normal.ipynb) | Follow the score for predicting hidden parts and compare that exercise with choosing a label. |
| [04 · Practice on all five groups](../04_progressive_finetune_ms_pd_vicreg.ipynb) | Look at the network before practice, after the first stage and after the second stage. |
| [05 · Inspect the descriptions](../05_representation_visualization.ipynb) | Find two nearby dots and consider what the map would need to show to tell whether the walks have similar timing. |
| [06 · Score unfamiliar recordings](../06_capstone_rf_vs_sjepa.ipynb) | Find two methods' predictions for the same walk and check which answer matches the dataset. |

To rerun our study, follow the environment instructions in the experiment README. We use Python 3.12, the prepared local recordings under `data/videos-gavd`, and the pose model file. Once those are in place, you can run the seven notebooks in order or use the commands below from the repository root. The final two commands check the primary saved results and run the two extra splits. [Environment and notebook instructions](../README.md) · [Source and clip preparation](../../../data/videos-ms/gavd-sequences/README.md)

```bash
cd experiments/multiple-sclerosis
uv sync --frozen
uv run python scripts/gavd5_cohort.py
uv run python scripts/gavd5_poses.py
uv run python scripts/gavd5_models.py
uv run python scripts/gavd5_models.py --verify
uv run python scripts/gavd5_repeat.py
```

Our pose script can reuse matching saved detections or estimate body points from the video. Add `--from-video` to the pose command to repeat the image measurements. Using a different video reader or pose estimator version can change those measurements. [Pose provenance](../artifacts/gavd5/poses_provenance.json)
