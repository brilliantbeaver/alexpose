# Can a stick figure tell us something about a walk?

Imagine watching a person's knees from the side. You can see each knee bend and straighten. Turn the camera toward the person's face and much of that same bend disappears from view. A computer trying to recognize a walking pattern faces the same problem. In this experiment we ask how much a computer can learn from moving dots on a screen, and how well that learning carries over to a different video.

The Gait Abnormality Video Dataset, or GAVD, gives each walking sequence a label. We used five labels. Questions about shuffling, left–right differences, movement at several joints, and muscle weakness motivated this study. The videos contain no direct measurement of muscle strength. A label tells us how the dataset grouped a walk. Checking a diagnosis would require information beyond these videos. Even the label “normal” tells us only which group the annotators chose. [GAVD inventory](../../../data/gavd/README.md)

## 1. Decide what would count as success

Our main question was whether a model that learns from partly hidden stick figures could recognize the five labels more accurately than a model given measurements of joint angles. We asked both models to predict the label of each sequence from an unfamiliar source video. We also tested a model that sees only how confidently the computer found each body point. If that model makes good predictions, the filming conditions and the visibility of different joints deserve attention.

A person can take several steps in a single recording. Different recordings can show different views of the same person. We can test performance on a new recording here. Patient identifiers would be needed to repeat the test with guaranteed new people.

## 2. Follow a sequence back to its source

A **frame** is one picture. A **source** is the full video that supplied the pictures. A **sequence** is the part of one source identified by the annotators. The source ID identifies the YouTube video. The sequence ID names a CSV file, a table with one row per annotated frame. Its columns include the frame number, camera view, dataset and gait labels, the source ID and URL, the dimensions of the annotation image, and the rectangle around the chosen person. The gait-event column can be empty.

Take the sequence named `cljo2wwu7001a3n6ljmqm39l6`. Its CSV labels the walk normal and gives a right-side view. It asks for frames 16 through 111 of source `3KnFt8bH3tE`. Counting both ends gives 111 − 16 + 1 = **96 pictures**. The decoder calls the very first picture number 0. It therefore uses positions 15 through 110. Subtracting 1 a second time would shift every picture used in the experiment. [Open the example CSV](../../../data/gavd/normal/cljo2wwu7001a3n6ljmqm39l6.csv)

![Bars compare the number of annotated sequences and the number with eligible video for each of the five labels.](gavd5-figures/cohort.svg)

| GAVD group | Expected in the request | CSVs found | Complete clips verified | Passed video review | Used by the models | Source videos used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal | 291 | 291 | 291 | 287 | 216 | 30 |
| Parkinson’s | 47 | 47 | 47 | 47 | 46 | 11 |
| Stroke | 76 | 76 | 75 | 75 | 62 | 16 |
| Cerebral palsy | 60 | 64 | 60 | 60 | 55 | 9 |
| Myopathic | 183 | 188 | 183 | 183 | 180 | 27 |
| **Total** | **657** | **666** | **656** | **652** | **559** | **93** |

All five folders were included in full. For cerebral palsy and myopathic gait, the numbers in the request match the saved clip counts. The source tables also describe walks whose footage could not be used. We kept their rows in the inventory so a reader can account for every sequence. [Cohort counts](../artifacts/gavd5/cohort_counts.csv) · [Individual decisions](../artifacts/gavd5/poses_index.csv)

Three YouTube videos remained private or unavailable when the team tried again. Nine sequences need those videos. One other video ended at frame 228 and its sequence needed frame 458. Four available normal sequences showed a map or distant street views where the annotations described a walker. Later checks excluded eleven stroke sequences from two recordings where the tracked person changed or the scene cut away. An additional 82 sequences supplied fewer than eight usable pose samples. Normal lost 71 sequences at this last step. Difficulty filming or detecting motion can change which walks end up represented in the results. [Media review](../../../data/videos-gavd/README.md) · [Source identity checks](../../aaai-worldmodels/docs/source_exclusions.json)

## 3. Turn each walker into a moving stick figure

The pose estimator marks 33 places on the body, including the shoulders, hips, knees and ankles. It also gives each point a confidence score. We sampled about ten pictures per second within each annotated interval and kept their actual frame numbers and times. For the 96-picture example, this gave 32 sampled pictures. All 32 passed the checks.

Before trusting a stick figure, the program checks whose body is being tracked. It scales the annotation rectangle to the downloaded image and checks whether the midpoint of the hips lies inside it. A large change in image proportions, poorly detected hips, or a hip midpoint outside that rectangle can make the sample unusable. A rectangle can hold more than one person, so a pass is still imperfect evidence about identity.

Next the program places the hip midpoint at the center and uses the distance to the shoulder midpoint as a ruler. Two walks can now be compared even if one fills more of the screen. A usable sample needs both hips and shoulders at confidence 0.5 or higher, a measurable torso, and at least six reliable points among twelve major joints. Missing coordinates enter the network with confidence zero. The next step chooses the sampled picture closest to each of 16 positions spread from start to finish. This gives each model the same input length. For a very short walk two positions can use the same picture. A long sequence covers more seconds than a short one. The same gap between two positions can therefore represent different amounts of real time.

![Measured pose samples from the study with visible body landmarks and connecting lines.](gavd5-figures/poses.svg)

This run reused stored detections tied to fingerprints of the source video, annotations, extractor and pose model. It calculated the person and joint checks again. A fresh image-level check of three frames in each group agreed with the stored decision on all 15 frames. This small check cannot settle how well the estimator worked in every frame. [Pose provenance](../artifacts/gavd5/poses_provenance.json) · [Fresh frame checks](../artifacts/gavd5/poses_spot_replay.json)

## 4. Give each recording one turn as a test

One retained source supplied 48 usable sequences. A random split of individual sequences could give the model very similar walks from that source in a lesson and then in its test. In the CSVs, 17 pairs of sequences even share some source frames. To prevent that, we made a list with one entry per media-eligible source, sorted it by ID, then divided the entries into five groups with a fixed shuffle. Each group received a similar mix of source labels before the later pose checks. All sequences from the same source kept that group's number through the pose checks. [Source assignments](../artifacts/gavd5/folds.csv) · [Overlapping sequences](../artifacts/gavd5/cohort_overlaps.json)

![Five training rounds. Each recording group takes its turn as the held-out test set.](gavd5-figures/folds.svg)

In round one, the first group took the test and the other four supplied the lessons. In round two, a fresh model learned from four groups and group two took the test. After five rounds every usable sequence had a prediction from a model trained on other sources. The test groups contained **20, 18, 20, 18 and 17** usable sources respectively. Because some sources supplied many more clips than others, the corresponding sequence counts were **120, 89, 173, 88 and 89**. The training budget was set in advance. The test scores played no role in choosing how long to teach a model.

## 5. Teach two ways of recognizing a walk

**Measure angles.** Imagine connecting a hip to a knee and the knee to an ankle. The angle between those two lines changes as the leg bends. The first model gets summaries of the left and right shoulder, elbow, hip and knee angles, including how much they vary and how different the two sides appear. These are angles in a flat picture. Two people moving alike can produce different measurements when filmed from different sides. A random forest uses 200 decision trees to combine clues from these measurements. A tree might split sequences into groups according to one angle and then split each group again using another angle.

**Learn a description.** The second model, Skeleton Joint-Embedding Predictive Architecture (S-JEPA), divides its 16 positions into four blocks. One joint observed across four positions makes one small input unit called a *token*. With 33 joints and four blocks, each walk has 132 tokens. During practice, the program hides some tokens. Picture covering the ankle part of a drawing while leaving some of the knee and hip visible. The model tries to match the hidden part's numerical description from a second network that saw the full drawing. That second network changes slowly during training. Hiding different parts creates many practice questions from the same walk.

![A student predicts a hidden motion description and a slowly updated teacher supplies a target using the full sequence.](gavd5-figures/teacher.svg)

![Two example masks drawn by the training mask generator across body points and four blocks of time.](gavd5-figures/mask.svg)

The network first practiced on four passes through the normal sequences from its training sources. It then practiced for six more passes on all five groups from those same training sources. During this second stage it also learned to give similar descriptions to slightly rotated or shifted versions of a walk, while retaining differences between walks. Selecting normal sequences for the first stage used the dataset label. Predicting the hidden description did not require a condition answer for each exercise.

We then taught a small classifier to read the learned numbers and choose one of the five labels. We repeated that step with the network before any practice, after normal-only practice, and after the six additional passes. During hidden-token practice each training sequence got one turn per pass, so a source with many sequences supplied more examples. When fitting the supervised classifiers the program gave the groups equal weight and gave the sources within each group equal weight. The untrained comparison answers an important question. How much can the classifier do if it sees the network's initial numbers before the network has learned anything from motion?

![How the training objective changed while the neural network practiced.](gavd5-figures/training.svg)

A projection squeezes many learned numbers down to two directions so we can draw each walk as a dot. Nearby dots have similar values along those two directions. The other directions are missing from the picture. We used training walks to choose the directions. A colorful patch on this chart alone cannot tell us how often a model names a new walk correctly.

![Two views of the learned descriptions, with training sequences in one panel and held-out sequences in the other.](gavd5-figures/projection.svg)

## 6. Count how often the labels match

Start with **sequence accuracy**. Add 1 for each right answer, add 0 for each wrong answer, then divide by the number of sequences. A model could get 216 of 559 right just by saying “normal” every time. That gives it 38.6% accuracy even though it misses every walk in four groups.

Our main score gives each source in a condition an equal voice and gives each of the five conditions an equal voice. First calculate the fraction correct within each source. Next average those fractions within each condition. Finally average the five condition scores. For example, suppose a condition has two videos. A model gets all ten sequences right in the first and misses the only sequence in the second. At the source level that condition scores (100% + 0%) ÷ 2 = **50%**. Simply counting clips would give 10 ÷ 11, or about **91%**. The main score is called *source-balanced macro recall* here.

| Model tested on held-out walks | Sequence accuracy | Main score |
| --- | ---: | ---: |
| Always choose the most common training label | 38.6% | 20.0% |
| Random forest given joint visibility and confidence | 39.4% | 26.7% |
| Random forest given angle summaries | **42.2%** | **33.6%** |
| Classifier on the untrained network's description | 31.5% | 30.0% |
| Classifier after normal-only practice | 30.9% | 29.2% |
| Classifier after practice on all five groups | 30.4% | 25.4% |

![Held-out performance for all six methods, including the two main models and four comparisons.](gavd5-figures/comparison.svg)

The forest using angles achieved the highest main score. Its advantage over the adapted network was **8.2 percentage points**. More practice on the hidden-token exercise did not improve label recognition on these held-out recordings. Visibility alone also carried some information about the labels. For example, one group might contain more side views than another. Testing visibility shows a possible shortcut. It cannot tell us which shortcut a particular model actually used. [All held-out scores](../artifacts/gavd5/models/metrics.csv)

Return to our 96-picture normal walk. Source `3KnFt8bH3tE` belonged to test group 4. The angle forest chose **normal**. The network after both stages chose **cerebral palsy**. The confidence-only forest chose **stroke**. The predictions came from the same 16 usable positions. They show why we look at many recordings and more than one model before drawing a conclusion. [Predictions for every sequence](../artifacts/gavd5/models/predictions.csv)

A **confusion matrix** lets you follow these mistakes. Find a row for a true dataset label and move across it to see which labels were predicted. For cerebral palsy, the angle forest named 14 of 55 sequences correctly and called 19 of them normal. The adapted network named 10 of the 55 correctly and called 16 normal. These are counts of walks, so clips from a long recording can contribute several times. [Complete confusion counts](../artifacts/gavd5/models/confusion.csv)

![The angle forest and the adapted network each have a grid showing their counts of correct predictions and label mix-ups.](gavd5-figures/confusion.svg)

## 7. Ask how sure we can be

What if our collection had contained a different mix of recordings? We built 2,000 new lists by drawing source videos from each label group, with replacement. Each list had the same number of source draws per group as the original. Selecting a video meant selecting both models' results for it. This pairing keeps an unusually easy or difficult recording on both sides of the comparison. We calculated the gap for every list and kept the middle 95% of those gaps. This procedure is called a paired bootstrap.

For the angle forest's advantage, the middle 95% ran from **0.5 to 15.6 percentage points**. That interval lies above zero, but its lower end is close to a tie. It describes uncertainty from changing the mix of these held-out sources, using the already trained models and their fixed predictions. A different training run, patient population, camera setup or collection process could change the result. Five folds gave each source a turn in the test. Those folds shared much of their training data, so counting them as five independent experiments would overstate the evidence. [Paired intervals](../artifacts/gavd5/models/intervals.csv)

The bootstrap keeps the trained models fixed. To see how the result changes when we train on different groups of recordings, we ran the entire five-fold experiment two more times. We shuffled source videos into new groups each time. A *seed* is the number used to reproduce a particular shuffle. With seed 43 the angle forest scored **37.3%** and the adapted network **29.0%**, a gap of **8.3 points**. With seed 44 they scored **34.1%** and **24.7%**, a gap of **9.3 points**. The gaps in both repeats favored the forest. Each of the 15 test groups contained all five labels. All three shuffles reused the same 559 sequences from 93 source videos. Testing on a new collection still matters. [Results by shuffle](../artifacts/gavd5/robustness/summary.csv)

## 8. Design the next experiment

1. **Test the camera explanation.** Compare left-side, right-side, front and back views within each label. Record how often joints pass the same checks in each view. A larger collection where each condition has a similar mix of views would make the comparison easier to interpret.
2. **Keep more of the movement.** The current model chose 16 positions per sequence. In 49 of the 559 sequences, fewer than eight *different* usable positions survived that final selection, even though each original sampled sequence had at least eight usable pictures. Try fixed-duration windows that preserve timing and then combine window predictions into one answer per sequence. Keep every window from a source together. [Timing and coverage by sequence](../artifacts/gavd5/models/sampling.csv)
3. **Check on new people and a new collection.** With permission and reliable person identifiers, reserve people and recording sites unseen during training. A view of the same person uploaded with a different YouTube ID can currently escape our source check. Direct measurements would be needed to test clinical explanations about strength, step length or left–right movement.

In the primary five-fold comparison, the angle forest recognized the five GAVD labels more reliably than the model that learned descriptions of motion. The best model still made more wrong answers than right ones across the 559 sequences. Deciding what a walker needs would require a different study with clinical evidence.

## Follow or rerun the seven lessons

| Lesson | Something to try |
| --- | --- |
| [00 · Find the walks](../00_overview_and_video_gallery.ipynb) | Find the difference between the inventory of CSVs and the number of available clips. |
| [01 · Extract a pose](../01_pose_extraction_from_raw_video.ipynb) | Locate the hips and see how a missing hip changes the visibility of the whole pose. |
| [02 · Build tokens and masks](../02_anatomical_mask_and_tokenization.ipynb) | Pick one joint and follow which of its time blocks the mask hides. |
| [03 · Practice on normal walks](../03_sjepa_model_and_pretrain_normal.ipynb) | Follow the change in the training objective and compare it with the goal of recognizing a label. |
| [04 · Practice on all five groups](../04_progressive_finetune_ms_pd_vicreg.ipynb) | Compare the network at the start, after the first stage, and after the second stage. |
| [05 · Inspect the descriptions](../05_representation_visualization.ipynb) | Find two nearby dots and ask which information might be missing from the flat chart. |
| [06 · Score unfamiliar recordings](../06_capstone_rf_vs_sjepa.ipynb) | Read the angle forest and neural network predictions for the same held-out sequence. |

The saved notebooks can be read with their outputs in place. To reproduce the measurements, use Python 3.12, the experiment environment, the checked source recordings under `data/videos-gavd` and the recorded MediaPipe model. Run lessons 00 through 06 in order using the instructions in the experiment README. For a terminal replay of the data and model steps, run the following from the repository root. The scripts fold fresh model training into five rounds and write the individual held-out predictions. [Environment and notebook commands](../README.md) · [Source video preparation](../../../data/videos-gavd/README.md)

```bash
cd experiments/multiple-sclerosis
uv sync --frozen
uv run python scripts/gavd5_cohort.py
uv run python scripts/gavd5_poses.py
uv run python scripts/gavd5_models.py
uv run python scripts/gavd5_models.py --verify
uv run python scripts/gavd5_repeat.py
```

The pose script can use matching source detections or compute detections from the videos. Adding `--from-video` requests fresh image inference throughout. The recorded run used matching source detections and the 15-frame replay described in step 3. Version differences in the decoder or pose estimator can change measurements on a fresh run.
