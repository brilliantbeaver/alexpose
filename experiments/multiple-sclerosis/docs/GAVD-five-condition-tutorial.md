# What can a stick figure tell us about the way someone walks?

Watch someone walk past you from the side. You can see how far their knee bends as they lift a foot. If they walk straight toward you, it can be harder to see that same bend. The person may be walking the same way in both cases, but the camera gives you different clues. Researchers who study walking from video want to know which clues still help when the next video was filmed somewhere else or from another angle.

The **Gait Abnormality Video Dataset (GAVD)** is a collection of walking videos with notes about what they show. A person's pattern of walking is called their **gait**. Some of the clues that motivated this study were short, shuffling steps, differences between the left and right sides, and how several joints move together. The study used five labels from the collection: normal, Parkinson’s, stroke, cerebral palsy and myopathic. The last label refers to a walking pattern associated with muscle problems. In this tutorial, “normal” is also a name for a dataset group. The researchers tested whether a computer could match these labels. Checking a person's health or measuring their muscle strength would require other evidence. [GAVD inventory and label guide](../../../data/gavd/README.md)

The researchers tried two ways to read the same moving stick figures. One measured familiar things such as how much a knee bends. The other practiced predicting what was hidden in a partly covered stick figure, then used what it had learned to help choose a label. Both methods had to answer using videos they had never seen during training. The researchers also tried giving a model only the scores that say how clearly the computer detected each body point. That test helped them ask whether the labels could partly be guessed from clues about what the camera and software could see.

## 1. Find the walk inside the video

A video is made of pictures called **frames**. The whole recording is the **source video**. A **sequence** is a stretch of frames that the dataset's annotators marked as a walk to study. One source can contain several sequences. Keeping track of where each sequence came from helps us find the right pictures and, later, make sure a model is tested on unfamiliar recordings.

Each sequence has its own table, stored as a CSV file. A row gives a frame number, the video ID, the walking label, the camera view and a box around the person the annotators chose. For example, one sequence shows a walk labeled normal from the person's right side. The table lists frames 16 through 111 of video `3KnFt8bH3tE`. That is 96 pictures because we count both the first and the last. The software that reads the video starts counting at 0, so it uses positions 15 through 110. The study subtracts one at that step to keep the pictures lined up with the notes. [The example sequence table](../../../data/gavd/normal/cljo2wwu7001a3n6ljmqm39l6.csv)

### How many walks made it into the study?

The team counted the notes first and then checked whether the matching pictures could be used. For cerebral palsy and myopathic gait, the initial expected counts of 60 and 183 matched the number of complete verified clips. The annotation folders contained a few more sequences in each group, so the team included those rows in its count. The last two columns show how many walks and recordings remained after all the checks described in this tutorial. [Original counts](../artifacts/gavd5/cohort_counts.csv) · [Decisions for individual walks](../artifacts/gavd5/poses_index.csv)

| Dataset label | Sequences listed | Complete clips verified | Passed initial video review | Sequences used | Source videos used |
| --- | ---: | ---: | ---: | ---: | ---: |
| Normal | 291 | 291 | 287 | 216 | 30 |
| Parkinson’s | 47 | 47 | 47 | 46 | 11 |
| Stroke | 76 | 75 | 75 | 62 | 16 |
| Cerebral palsy | 64 | 60 | 60 | 55 | 9 |
| Myopathic | 188 | 183 | 183 | 180 | 27 |
| **Total** | **666** | **656** | **652** | **559** | **93** |

![The number of listed sequences and the number that passed the initial video review, shown for each label.](gavd5-figures/cohort.svg)

Nine sequences depended on three unavailable videos, and one sequence needed frames beyond the end of its recording. Four clips labeled normal showed a map or distant street views where the notes described a walker. Later checks removed 11 stroke sequences from two videos because the scene cut away or the software switched to another person. Of the 641 sequences left after those checks, 82 had too few clear stick figures. That last step removed 71 sequences from the normal group. If certain views or kinds of walks are harder to track, the final group of walks can differ from the one the team started with. [Video review](../../../data/videos-gavd/README.md) · [Checks for cuts and changes of person](../../aaai-worldmodels/docs/source_exclusions.json)

## 2. Turn the walker into a moving stick figure

The program that finds body points is called a **pose estimator**. It looks for 33 points, including the shoulders, hips, knees and ankles, and gives each point a confidence score. A high score means the program is more sure of its estimate. The team checked about ten pictures per second and saved the time of each picture. In the 96-picture example, the program checked 32 pictures and all 32 passed.

In each picture, the program first checks whether the point halfway between the hips is inside the box around the chosen person. It adjusts the box to match the size of the downloaded picture. If the hips are hard to find, the picture has very different proportions, or the hips fall outside the box, the program drops the detection from that picture. A box can contain more than one person, so the team also needed the video checks described above.

The computer then uses the middle of the hips as the center of the stick figure and the distance up to the middle of the shoulders as a ruler. This helps it compare figures when one person takes up more space on the screen. For a picture to count as usable, both hips and both shoulders need confidence scores of at least 0.5, the torso needs to be large enough to measure, and at least six of twelve main body points need to be reliable. A walk needed at least eight usable pictures to be used by the models. [Pose checks and saved detections](../artifacts/gavd5/poses_provenance.json)

![Examples of the body points and connecting lines measured in the five groups.](gavd5-figures/poses.svg)

The team reused body points that had already been saved after checking they came from the same videos, frames and pose model. They reran the check for whether the hips fell inside the person's box on three newly read pictures per group. The check gave the same decision on all 15 pictures. To see how often the software puts a knee or ankle in the right place, a follow-up could compare its points with ones marked by people. [Fresh picture checks](../artifacts/gavd5/poses_spot_replay.json)

### Fit walks of different lengths into the same number of pictures

The two methods needed a common way to compare short clips with long ones. The team marked 16 equally spaced times from the beginning to the end of each sequence and chose the closest sampled picture to each mark. A short clip can use the same picture twice. A chosen picture can also have missing points. The network receives a zero confidence score for those points, and the angle method uses an angle only where it can see all three points needed to measure it.

The diagram uses five marks to make the idea easier to see. A mark halfway through a two-second clip is at one second. The same mark in a four-second clip is at two seconds. The order of the movement survives, but the time between the marks varies by clip. That makes it harder to tell how quickly someone took their steps from these inputs alone. [Saved timing and coverage for each sequence](../artifacts/gavd5/models/sampling.csv)

![Five time marks for a two-second clip and a four-second clip. The halfway marks line up, even though one falls at one second and the other at two seconds.](gavd5-explanations/sampling-time.svg)

## 3. Give each source video a turn in the test

One video supplied 48 walks that passed all the checks. Some walks from the same video even shared pictures. If we shuffled the walks one by one, a model could train on part of a recording and then get credit for recognizing a nearly identical clip from it. That would make it harder to tell how the model handles a new recording. The team shuffled whole source videos into five groups, called **folds**, with a similar mix of labels. Every walk from a source kept the same group number. [Source groups](../artifacts/gavd5/folds.csv) · [Walks that shared frames](../artifacts/gavd5/cohort_overlaps.json)

![Each of the five source groups takes a turn in the test while the other four groups supply training examples.](gavd5-figures/folds.svg)

In the first round, the team trained on four groups and tested on group 1. It started with fresh models in the next round, trained them on groups 1, 3, 4 and 5 and tested on group 2. After five rounds, each of the 559 walks had a prediction made by a model that had never trained on its source video. The researchers chose how long to train before seeing the test results. The split uses YouTube video IDs, so a person who appears in two uploads could still show up in both training and testing.

## 4. Teach the models to read the stick figures

### Measure how the joints bend

To measure a knee angle, draw a line from the knee to the hip and another from the knee to the ankle. As the knee bends, the angle between the lines changes. The first method summarized the angles at the shoulders, elbows, hips and knees. The summaries included how much the angles varied across the pictures and how different the left and right sides looked. These were measurements in a flat image, so camera direction could affect them.

The model that used these measurements is called a **random forest**. It learns many small sets of rules called decision trees. One tree might start by sorting walks by how much a knee angle changes, then use a shoulder angle to split one of those groups again. In this study, the forest combined the predictions of 200 trees to choose a label.

### Practice on partly hidden movement

A person looking at a drawing with the ankle covered can still use the hip and knee to get a clue about what the leg is doing. The second method used a related exercise. It split the 16 pictures into four blocks of four. The information for one body point in one block is called a **token**. With 33 body points and four blocks, there were 132 tokens for a walk. The program hid some of them, a step called **masking**. It could cover part of a leg for one block of time and make a different practice problem by covering another part on the next try.

![Examples of which body points are visible or hidden in each block of time.](gavd5-figures/mask.svg)

A network is a program that can learn to turn its inputs into useful numbers. Here a **teacher** network saw the full stick figure and turned the movement into a set of numbers. A **student** network saw the partly covered version and tried to predict the teacher's numbers for the hidden parts. The teacher changed slowly as the student learned. The goal was to learn a description of motion that could help with a later task. This method is called **S-JEPA**, short for Skeleton Joint-Embedding Predictive Architecture.

![The student uses the visible parts of the walk to predict the teacher's description of the hidden parts.](gavd5-figures/teacher.svg)

The student first made four passes through the training walks labeled normal. Then it made six passes through training walks from all five groups. In the second stage, the team added an exercise that encouraged the network to give similar descriptions to slightly rotated or shifted copies of the same walk while keeping some variety in the descriptions. The normal label helped select the walks in the first stage. The answer to each hidden-part exercise came from the teacher network.

![Training scores over four passes using normal walks and six more using walks from all five groups.](gavd5-figures/training.svg)

To test whether that practice helped with the five labels, the team trained a small label picker, or **classifier**, to read the network's descriptions at three points: before the network practiced, after the first stage and after the second stage. The starting point matters because the classifier can sometimes use patterns in the network's numbers even before the network has practiced. During practice, every selected walk got one turn per pass. When fitting the models that chose labels, the team gave equal weight to the five labels and equal weight to the videos within each label.

Each walk's description contains many numbers. The team made a map that keeps just two directions of variation so that each walk can be drawn as a dot. It chose those directions using training walks and used the same map for the test walks. Two nearby dots have similar values in the directions shown. They may differ in other ways, which is why the team counted predictions to see how well the labels were recognized. [Model settings and training record](../artifacts/gavd5/models/run.json)

![A map of the network's descriptions, with training walks and test walks shown on the same two axes.](gavd5-figures/projection.svg)

## 5. Count correct answers without letting one video dominate

One natural score is **sequence accuracy**, the share of walks whose predictions match their labels. It is easy to calculate, but a model could get 216 out of 559 walks right, or 38.6%, by guessing normal every time. It would get zero walks right in four of the five groups. A video with many clips would also count more than a video with only one clip.

The team wanted every label to receive equal weight and every source video within a label to count equally. Imagine that one video has ten clips and the model gets all ten right. A second video under the same label has one clip and the model gets it wrong. Counting all the clips together gives 10 out of 11, or about 91%. Giving the two videos equal weight gives the average of 100% and 0%, which is 50% for that label.

![Video A scores 100% and Video B scores 0%. Their average is 50% for this label. The main score averages the five label scores.](gavd5-explanations/averaging-scores.svg)

The researchers repeated that calculation within each of the five labels and then averaged the five label scores. The full name for this main score is **source-balanced macro recall**. Here, *recall* is the share of walks with a given label that the model gets right, and *macro* means averaging the label scores equally.

## 6. Read the results and see where the models got confused

The table includes a simple guessing rule and a check for clues about visibility. For the visibility check, a forest received the average confidence for each body point across the 16 pictures. Missing or unreliable points counted as zero. The forest received no information on where the points were or how their positions changed. This lets us see how much a method can pick up about the labels from detection quality alone. [Saved scores for all six methods](../artifacts/gavd5/models/metrics.csv)

| Method tested on unfamiliar videos | Sequence accuracy | Main score |
| --- | ---: | ---: |
| Guess the most common training label | 38.6% | 20.0% |
| Random forest using confidence scores | 39.4% | 26.7% |
| Random forest using angle measurements | **42.2%** | **33.6%** |
| Classifier using the network before practice | 31.5% | 30.0% |
| Classifier using the network after practice on normal walks | 30.9% | 29.2% |
| Classifier using the network after both stages | 30.4% | 25.4% |

![The two scores for each of the six methods, including the angle model and all three stages of the network.](gavd5-figures/comparison.svg)

The angle forest had the highest main score, **33.6%**, which was **8.2 percentage points** ahead of the network after both stages. It still matched the labels of fewer than half of the 559 walks. The network's score was highest before it practiced, so this run gives us a reason to examine what the training exercise actually helped the network learn. The confidence-only model also beat the most-common-label rule on the main score. For example, if one label contains more side views, the software might find certain points more easily in that group. The confidence scores show that detection quality carried clues about labels, but they leave open where those clues came from and how much the other models relied on them.

The 96-picture example came from a video in test group 4. The angle forest called it normal, matching the dataset. The network after both stages called it cerebral palsy, and the confidence-only forest called it stroke. A single example shows how the models can disagree. To see which mistakes happened often, use the grid below, called a **confusion matrix**. Find the row for the dataset label and read across to the column for the model's answer. The angle forest matched 14 of 55 cerebral palsy labels and called 19 of those walks normal. The network after both stages matched 10 and called 16 normal. These are counts of walks. Where one video has several clips, it can contribute several marks to the grid. [Predictions by walk](../artifacts/gavd5/models/predictions.csv) · [Complete counts of label matches and mistakes](../artifacts/gavd5/models/confusion.csv)

![Grids showing which labels the angle forest and the network after both stages predicted for the walks in each dataset group.](gavd5-figures/confusion.svg)

## 7. See how much the result changes when videos are regrouped

A video that both models find easy or hard can affect the scores, and a video where they disagree can affect the gap between them. To see how sensitive the gap was to the mix of recordings, the team made 2,000 new lists by drawing from the same test videos within each label. Think of drawing a slip from a hat, writing down the video ID and putting the slip back. Some videos will appear more than once, while others will be absent. Whenever a video came up, the team used both models' saved predictions for it. That kept the comparison fair across the lists. This technique is called a **paired bootstrap**.

The team worked out the angle forest's lead on each list and kept the middle 95% of those gaps. The range was **0.5 to 15.6 percentage points**. The lower end is close to a tie. This estimate shows what happened when the mix of videos changed and the predictions stayed fixed. It leaves open how much scores would change if the models were trained again or tested on other people or cameras. [Intervals calculated from the paired draws](../artifacts/gavd5/models/intervals.csv)

The team also regrouped the videos to see how the results would change when the models trained on different examples. It reshuffled the source videos twice and retrained both methods for all five rounds each time. The angle forest led by **8.3 points** in the first repeat (37.3% to 29.0%) and **9.3 points** in the second (34.1% to 24.7%). The same method led in all three splits of these 93 recordings. An independent collection would give the team evidence about how often that lead carries over to somewhere new. [Scores for all three splits](../artifacts/gavd5/robustness/summary.csv)

## 8. Plan the next experiments

The clearest finding is that ordinary angle measurements worked better here than the description learned by this version of S-JEPA. The small scores and the clues in detection confidence make it especially important to check what the models are picking up before trying to raise the score. These follow-ups would help the researchers tell what they are improving.

| What the current study leaves open | What to test next |
| --- | --- |
| Detection confidence helped predict the labels, and many walks were dropped when body points were hard to track. **How much does the camera view affect the answer?** | Start by comparing camera views and pose failures within each label, including excluded clips where the footage is available. Then compare the models on a set with a similar mix of views for each label. If the team can film new walks, record the same walk from two angles and check how often the prediction changes. |
| In 49 of the 559 sequences, the 16 chosen positions contained fewer than eight different usable pictures. **Would keeping the original timing and more of the movement help?** | Compare the current input with short stretches of video that all cover the same amount of real time. Give both methods the same stretches, combine their answers into one answer per walk, and keep all stretches from each original video together in training or testing. |
| The last stage changed the mix of training walks, added more practice and introduced the exercise with rotated and shifted copies. **How much did each change affect the label scores?** | Run comparisons that change one part of the exercise at a time. For example, give two copies of the network the same walks and the same number of passes, then add the rotation-and-shift exercise to only one. Use the same test videos and compare both with the angle forest and the network before practice. |
| The study separated video IDs, and the same person could be in more than one video. **Do the results carry over to new people and places?** | With permission, collect or identify recordings that can be grouped by person and recording site. Set aside people and a site the models never train on. If the team wants to study strength or step length, collect those measurements too so it can compare model predictions with measurements of the walkers. |

Pick one of these experiments and write down what you would keep the same, what you would change and what result would make you reconsider your explanation. For example, if the same walk often receives different labels when filmed from two angles, the team would have a direct reason to test ways of making the model less sensitive to the camera. [Timing evidence](../artifacts/gavd5/models/sampling.csv) · [Full study record](../artifacts/gavd5/study.json)

## Explore the seven notebook lessons

Each notebook contains an explanation, code and saved results. You can open the notebooks in order and read the saved outputs. The activities below connect each notebook to an idea in this tutorial.

| Lesson | Something to look for |
| --- | --- |
| [00 · Find the walks](../00_overview_and_video_gallery.ipynb) | Find a group with more annotation tables than complete clips and trace where the difference comes from. |
| [01 · Extract a pose](../01_pose_extraction_from_raw_video.ipynb) | Find the hip points. Follow what the program does when it has too little confidence in one of them. |
| [02 · Build tokens and masks](../02_anatomical_mask_and_tokenization.ipynb) | Pick one body point and follow which blocks of time the program hides. |
| [03 · Practice on normal walks](../03_sjepa_model_and_pretrain_normal.ipynb) | Follow the score for predicting hidden parts and compare that exercise with choosing a label. |
| [04 · Practice on all five groups](../04_progressive_finetune_ms_pd_vicreg.ipynb) | Look at the network before practice, after the first stage and after the second stage. |
| [05 · Inspect the descriptions](../05_representation_visualization.ipynb) | Find two nearby dots and consider what the map would need to show to tell whether the walks have similar timing. |
| [06 · Score unfamiliar recordings](../06_capstone_rf_vs_sjepa.ipynb) | Find two methods' predictions for the same walk and check which answer matches the dataset. |

If you want to rerun the study, begin with the environment instructions in the experiment README. You will need Python 3.12, the prepared local recordings under `data/videos-gavd` and the pose model file. Once those are in place, run the seven notebooks in order or use the commands below from the repository root. The final two commands verify the primary saved results and run the two extra splits, respectively. [Environment and notebook instructions](../README.md) · [Source and clip preparation](../../../data/videos-ms/gavd-sequences/README.md)

```bash
cd experiments/multiple-sclerosis
uv sync --frozen
uv run python scripts/gavd5_cohort.py
uv run python scripts/gavd5_poses.py
uv run python scripts/gavd5_models.py
uv run python scripts/gavd5_models.py --verify
uv run python scripts/gavd5_repeat.py
```

The pose script can use matching saved detections or make them from the video. Add `--from-video` to the pose command to estimate body points from the pictures again. Different versions of the video reader or the pose estimator can produce different measurements. [Pose provenance](../artifacts/gavd5/poses_provenance.json)
