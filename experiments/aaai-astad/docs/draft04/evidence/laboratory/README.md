# Laboratory reconstruction and ranking

The source measurements are synchronized Plug-in Gait joint angles from the public C3D archives. One prespecified walking trial entered preparation per participant. The [trial inventory](trial_inventory.csv) gives the member path, content hash, phase-independent clock and number of admissible nonoverlapping windows. Ten of 138 healthy trials were too short or lacked window support, leaving 128 healthy trials and all 50 stroke trials. The 178 trials supply 264 windows and 1,424 participant–scenario scores for each method. [Data publication](https://www.nature.com/articles/s41597-023-02767-y)

The [participant roles](participant_roles.csv) keep 76 healthy participants in fitting, 20 in reference and 32 in testing in each fold. The [matching pairs](historical_matches.csv) were extracted from the fingerprinted demographic ledger, retaining its pair IDs and folds. The sensitivity includes 45 healthy and 45 stroke participants, matched without replacement on reported sex and age within five years.

| Training draw | Visible AUROC | Anatomical repair AUROC | Paired difference and fixed-fit 95% interval |
| --- | ---: | ---: | --- |
| [Seed 42](seed_42/summary.json) | 0.9550 | 0.9488 | −0.0063 [−0.0294, 0.0156] |
| [Seed 73](seed_73/summary.json) | 0.9550 | 0.9425 | −0.0125 [−0.0400, 0.0100] |

At seed 42, same-joint interpolation reached 0.9513, own-leg repair 0.9531, exchanged both-leg repair 0.9463 and clean input 0.9613. The age- and sex-matched contrast was −0.0020 [−0.0276, 0.0237]. Training and selection use healthy participants only. The [internal decisions](seed_42/selection.json) record a zero both-leg multiplier for fold 0 under both training policies. A zero multiplier returns the retained own-leg baseline. Its predictions still count in the analysis. [Source scores](seed_42/participant_scores.csv) · [All scenarios](seed_42/scenario_scores.csv)

The [error rows](seed_42/participant_errors.csv) retain sums of squared angle errors and counts of originally measured coordinates. The participant mean gives each eligible participant equal weight. Interpolation is restricted to a gap bracketed by visible endpoints, which reduces its number of scoreable answers. The notebook shows its support beside each error estimate. The earlier 109-of-128 comparison concerned six angles under random masks. This challenge concerns the knee and ankle together for eight samples.

The preparation and fit commands are in the [package README](../../README.md). Preparation validates the published sizes and MD5 fingerprints for both entire archives. The [preparation record](preparation.json) adds SHA-256 for the downloads and derived inputs and the measured preparation time. Each run includes a pre-fit identity and its seed and measured fit time. The manuscript and slides read the primary result at seed 42; seed 73 is a declared repeat. Notebook 22 reopens a raw C3D member, rebuilds the gap scenarios and distances for all participants, and checks all six methods against the saved rankings. The full arrays and checkpoints are local under `artifacts/draft04/laboratory/`.
