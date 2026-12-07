# Forecasting the next step from gait video

Open the [24-slide illustrated tutorial](draft04.html) or download its [searchable vector PDF](draft04.pdf). The HTML works offline and links each result to its local evidence. Use the arrow keys or the navigation buttons to move between slides. The [tutorial entry point](tutorial.html) opens this version.

The new study starts with an observable question. If a model knows the current posture and the amount of recent movement, does knowing the direction of that movement improve a forecast? The model responded strongly when the signs were reversed. Adding signed slopes to a separately trained model produced little change in mean error across 26 normal recording groups. For the sixteen-sample posture model, forecasts lost to persistence on 90 exercise recording groups. They improved on persistence in the other six contexts combined. Removing 42 windows with overlapping annotations from one recording preserved these directions. On 202 groups in seven additional GAVD contexts, taking half the learned step gave lower average error than holding the pose or taking the full step. The eight-sample half-step advantage also persisted without exercise. A weight estimated from movement earlier in the same clip gave a similar average error. [Exercise sensitivity](../artifacts/draft04_coverage/exercise_transport_sensitivity.csv) · [Fixed half-step comparisons](../artifacts/draft04_adaptive/adaptive_half_contrasts.csv)

| Slides | What the reader can follow |
| --- | --- |
| 1 to 6 | The observation timeline, neurological motivation, full GAVD attrition and a measured sequence of six body postures establish what the camera captures. |
| 7 to 10 | The feature comparison and reversal check distinguish reliance on a direction from the extra forecast skill it provides. |
| 11 to 14 | The normal-trained transition is evaluated across recording contexts. A three-block experiment compares a fixed half step with a weight estimated from the observed past. |
| 15 to 22 | The earlier benchmark explains its full-image extraction, source grouping, masking, trajectory example, anomaly ranking and frozen transfer. |
| 23 and 24 | A fixed movement cutoff transfers to a separate dataset, and the closing slide explains what the results support. |

## What the two cohorts measure

The expanded study uses 4,458 nonoverlapping windows from 1,376 sequences, 315 original uploads and 275 related recording groups. The five requested labels contribute 1,318 windows from 469 sequences and 78 groups. There are 26 normal groups. The seven additional folder labels are abnormal, antalgic, exercise, inebriated, pregnant, prosthetic and style. They broaden observable movement and recording contexts. Their names do not establish seven additional neurological diagnoses. One window lacked the support required by the shorter-origin mixture experiment.

The earlier benchmark used a full-image detector, person-box checks and a different window procedure. It retained 2,815 windows, 456 sequences and 91 original recording groups. Its frozen external test used 90 coded participants with normal, osteoarthritis and Parkinson’s annotations. The slide headings and captions identify the applicable cohort. The current data support comparisons across recordings. Unknown person overlap, unverified clinical labels and acquisition differences limit generalization to patients. [Expanded cohort and coverage](../docs/draft04/cohort.md) · [Earlier cohort](../docs/draft03/cohort.csv)

## Rebuild the tutorial

From the repository root, use Python with NumPy and a local installation of Chrome or Chromium. The project environment supplies NumPy. The following command selects it from the repository root.

```bash
uv run --project experiments/aaai-worldmodels python experiments/aaai-worldmodels/scripts/build_draft04_slides.py
```

This checkout also rebuilt the deck using the existing Python 3.12 environment at `experiments/aaai-astad/.venv/bin/python` with the same script.

The [generator](../scripts/build_draft04_slides.py) reads the earlier publication tables and the completed draft04 cohort, directional, mixture and cutoff results. It checks the coordinate-archive and window-index hashes before drawing the selected real pose strip. SVG text, lines and landmarks remain editable in the HTML. The PDF preserves text and vector paths. Chrome is required only for PDF export. Set `CHROME_BIN` to its executable if it is installed in a nonstandard location, or append `--html-only` to build the browser version.

To follow the underlying calculations, open [the direction notebook](../27_motion_direction_forecasting.ipynb), [the full GAVD coverage and transport notebook](../28_gavd_coverage_and_transport.ipynb), [the adaptive transition notebook](../29_adaptive_posture_forecasting.ipynb) and [the external threshold notebook](../30_threshold_transport.ipynb). The [three-page short paper](../docs/draft04/draft-short/main.pdf), [six-page full paper](../docs/draft04/manuscript.pdf), [accessible manuscript text](../docs/draft04/manuscript.md) and [draft04 guide](../docs/draft04/README.md) present the full study and supporting evidence. For the full earlier comparison, use the [40-slide reference tutorial](reference_v2.html) or its [PDF](reference_v2.pdf). The [iteration02](iteration02.html) and [restart](restart.html) decks retain their earlier research questions.
