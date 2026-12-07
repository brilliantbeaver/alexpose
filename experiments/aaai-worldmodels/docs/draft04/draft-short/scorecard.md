# Independent review of the empirical short paper

A research referee who did not write this paper examined the scientific claims, numerical results, PDF and author-kit requirements. The ratings below are that referee's judgment about the current paper. They do not estimate the probability of acceptance.

| Round | What the referee found | What changed |
| --- | --- | --- |
| 1. Numerical and scientific reading | The primary upper confidence limit rounds to 1.49 thousandths. The initial draft said 1.48. The caption could be read as one dot per recording. The acronym GAVD and the timing of landmark availability needed clarification. | Corrected both rounded limits, explained that each dot averages paired recording differences, expanded the dataset name, and specified that the prefix contains observed coordinates and their masks. |
| 2. Rendered paper and figure | The figure included some 8-point text. The referee accepted the matched comparisons and found the paper appropriately circumscribed, while emphasizing the modest methodological novelty and missing independent patient evaluation. | Enlarged all chart text to 10 points at final size. Shortened labels and increased the gap between axes. The referee confirmed the corrected interval, figure sizes and clean layout on all three pages. |
| 3. Author-kit production check | The editable chart export embedded CID fonts with Identity-H encoding. | Generated the same figure using outlined vector glyphs. The final paper contains only embedded Type 1 text and math fonts. The figure contains no embedded fonts. |

| Criterion | Independent score out of 5 |
| --- | ---: |
| Fit to the workshop | 4 |
| Methodological novelty | 3 |
| Controls | 5 |
| Uncertainty reporting | 4 |
| Transport evidence | 3 |
| Neurological interpretation | 3 |
| Clarity | 5 |

**Overall referee assessment: 8/10.** The reviewer emphasized that the adaptive rule and its comparators are tested against identical held-out observations. The new predictor still lacks an independent clinical validation cohort, and averaging forecasts has a substantial literature. The paper describes its finding as a benchmark result on how much movement to forecast.

The plotted fixed-half comparisons were added after the primary adaptive comparison had been inspected. The paper retains that distinction, includes the exercise-excluded sensitivity, and gives the less conclusive result for the four clinical annotation folders. [Exact published files](build.json)

The referee independently rendered and accepted the final PDF with SHA-256 `e8225cfd4360376874446cb3acec1ab3e62e756caed54ffceaa033c1af146d5d` after the vector outlines were applied.

## Final cross-review

A second reviewer requested that the abstract quantify the size of the training cohort and that the paper make the exercise composition, the available scale information, and the normal-calibrated benchmark easier to find. The final text adds the 20 or 21 training groups per fold, the 565 exercise windows from 90 groups, the explicit use of blocks A and B for scaling, and the fixed half's gain of 14.47 [10.81, 18.34] over the training-calibrated constant. The five submission keywords match those proposed for OpenReview. The submission abstract matches the manuscript after accounting for TeX punctuation and spacing.

The independent referee rechecked these values and all three rendered pages. The final score remained 8/10. The accepted PDF has SHA-256 `8cb17d881747c4ac4705779aa559432dccdec3da3c478969f21ff4be63129ae2`. The source ZIP compiled in an empty directory and reproduced the final PDF text.

The last revision added the independent Claude critique to the AI disclosure. The referee inspected the closing page and accepted the final three-page PDF, SHA-256 `53dc8d41c03277a01287525fdc1c5b2de6b6290c6b17305b7053d4a2ad93319a`. The independently unpacked Overleaf archive reproduced its text.

The short paper subsequently added Jason Liu and Sophia Fan as its second and third authors. The rebuilt three-page PDF and packaged source were checked for the revised byline. The current files are identified in the build receipt.
