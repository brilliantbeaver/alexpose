# How the manuscript changed

These are editorial judgments on a five-point scale, not predictions of acceptance. A score of 1 means the draft supplies little direct evidence for the dimension. A 3 means the evidence is informative but limited by a material alternative explanation. A 5 requires a clearly specified claim with a direct test and an appropriate account of its limits. Workshop fit refers to the contribution as an evaluation of movement observations for a medical world model. Transport refers to evidence across acquisition contexts or people. Scores across columns should not be added. A clear manuscript cannot compensate for an invalid split.

| Manuscript | Workshop fit | Novelty | Controls | Uncertainty | Transport | Neurological interpretation | Clarity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Draft 01 | 3 | 3 | 3 | 3 | 2 | 3 | 3 |
| Draft 02 | 3 | 3 | 4 | 3 | 2 | 3 | 4 |
| Draft 03 | 4 | 3 | 4 | 4 | 3 | 3 | 3 |
| Draft 04, first integrated version | 4 | 3 | 4 | 4 | 4 | 3 | 4 |
| Draft 04, full after review | 4 | 3 | 5 | 4 | 4 | 3 | 4 |
| Draft 04, short after review | 4 | 3 | 5 | 4 | 3 | 3 | 5 |

The first three rows are a retrospective assessment of the actual drafts. The last three rows draw on the independent referee’s initial and final assessments of draft 04. The comparison between formats and the short manuscript's own revision scores accompany the [short paper](draft-short/README.md).

## Draft 01

The strongest result was a 33.5% reduction in normal-source error relative to carrying the last pose forward. The comparison with a separately fitted own-leg model did not establish the hypothesized timing-specific advantage. A current-posture transition was already stronger than the bilateral predictor. The 0.793 AUROC for excess forecast error raised a second question. A gait with small excursions can be easy to forecast even if those excursions are clinically unusual.

**Revision decision.** Compare the abnormality ranking with a score based only on realized movement. Keep uncertainty at recording level and identify prior exposure to GAVD outcomes. A positive comparison with persistence alone cannot resolve the bilateral hypothesis. [Draft 01](../draft01/manuscript.md)

## Draft 02

The low-movement comparator reached pooled AUROC 0.806 and exposed a credible explanation for the excess-error result. The paper identified that comparator as post hoc and retained the original analysis. Both results still came from the same GAVD archive. A threshold or model chosen after seeing them would require evaluation in another population.

**Revision decision.** Lock the score direction and evaluate both the candidate and its strongest simple comparator on the same recordings, then apply them to a separately collected dataset. Explain which observations are available before a forecast and which become available only afterward. [Draft 02](../draft02/manuscript.md)

## Draft 03

Matched corruption budgets made the masking comparison interpretable. The conditional score gave AUROC 0.462 internally and 0.591 externally, below low realized movement in both populations. The paper's extensive controls made the negative result credible. They also divided the reader's attention among masking, normal-reference calibration, representation learning, and clinical interpretation. The five-category cohort left most of GAVD outside the forecast evaluation.

**Revision decision.** Make the magnitude of the proposed transition the central experimental decision. Use all available annotation categories, explicitly track disjoint footage, test movement direction against a refitted control, and transport an actual cutoff alongside AUROC. Keep the older full-frame results under their original identity. [Draft 03](../draft03/manuscript.md)

## Draft 04, first integrated version

The new cohort and fixed-half comparison made the transport question concrete. The initial explanation of the pooled posture reversal gave too little weight to exercise recordings, and the first figures used labels that shrank too far in a single column. The external cutoff also inherited an older grouping scheme.

**Revision decision.** Show the results with exercise removed, give camera views equal weight in a sensitivity analysis, and exclude all 42 windows that intersect conflicting annotations. Recompute the cutoff after grouping related uploads. Check the effect of correlated signed and unsigned features. Draw graphs at publication size and check the embedded text. [Review and dispositions](review.md)

## Draft 04, submission choice

The full version explains three distinct failures a reviewer might otherwise conflate. A predictor can respond to motion direction without earning an incremental forecast gain. A transition that works well on normal recordings can lose accuracy in a particular mixture of tasks. A useful ranking can also yield an unusable cutoff. Its breadth is valuable for the benchmark, but the clinical transfer experiment uses the earlier extraction and cannot independently validate the new predictor.

The short empirical paper has one question, one adaptive-rule comparison and one concrete alternative explanation. It reports how the fixed half fares against persistence and the full transition, how often it helps, and where the evidence weakens. This makes the short track the stronger editorial choice for this workshop. The next substantive improvement would be to freeze the half-step and adaptive methods and test them on newly acquired, independently identified walkers at another site with matched camera views and measured gait events. More GAVD windows cannot supply that test.

## How the notebooks informed the choice

The early notebooks tested representation learning and classification. Their held-out classifier cohort covered 17 sources, including one cerebral palsy source, while the forecasting cohort had 19 held-out sources. Those experiments did not establish that JEPA beat the Random Forest or that latent dispersion was clinically calibrated. These are different tasks, cohorts and splits from the new normal-only forecast. We kept that evidence as development history. [Early empirical review](../final_scientific_review.md)

The restart notebooks made native time, target support, normal-only training, and source-grouped forecasting explicit. Notebook 16 investigated whether apparent anomaly ranking could follow from movement amount. Notebooks 20–26 extended the design to masking, score calibration and external participant-level transfer. We used their executed results and documented limitations to choose the new displacement experiment. We did not rerun the historical neural training or claim its scores as new results. [Restart study](../draft01/README.md), [movement comparator](../draft02/README.md), and [reference-study execution record](../reference_v2/notebook_execution.json)
