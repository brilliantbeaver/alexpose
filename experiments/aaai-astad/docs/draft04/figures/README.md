# Figures

Each figure has an editable SVG and a PDF for typesetting. The [visual generator](../../../scripts/draft04_visuals.py) reads the following evidence.

| Figure | Data and reading |
| --- | --- |
| [Paired masks](paired_masks.svg) | The [mask audit](../evidence/prediction/mask_audit.json) identifies the grouped and exchanged banks. The same position in the two grids refers to the same joint and time. Teal cells are the scored subset of the hidden positions. |
| [Paired completion losses](paired_losses.svg) | Each point is a difference calculated from the [same normal recording](../evidence/prediction/archived_normal_losses.csv). An orange diamond is the mean of the 28 paired differences in squared torso lengths. |
| [Matched training effects](mask_training_effects.svg) | Changes in squared coordinate error and their grouped-minus-exchanged interaction for two independent training draws. A negative value favors exchanged-column training. [Source effects](../evidence/prediction/full/new_paired_effects.csv) |
| [Laboratory knee trace](angle_example.svg) | The [trial inventory](../evidence/laboratory/trial_inventory.csv) provides the first selected stroke trial. The producer evaluates its first window with the frozen outer-fold model. The shaded block contains eight samples withheld from both repairs. |
| [Anomaly-ranking differences](ranking_effects.svg) | The recording intervals come from the [detection evidence](../evidence/detection/). The laboratory intervals come from the [primary run](../evidence/laboratory/seed_42/summary.json). Zero means the two treatments have the same AUROC. |

The [slides](../slides/tutorial.md) also include a traced ankle from a real web recording, the cohort and data flow, the four-condition ranking results and a recording pair whose ordering reversed after repair.
