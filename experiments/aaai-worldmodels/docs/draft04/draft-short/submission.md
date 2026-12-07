# Submission text

**Title**  
How Much of a Predicted Gait Movement Should We Trust?

**Authors in submission order**

1. Alexander Mui, Aspiring Scholars Directed Research Program
2. Jason Liu, Aspiring Scholars Directed Research Program
3. Sophia Fan, Aspiring Scholars Directed Research Program
4. Theodore Mui, Stanford University
5. Phil Mui, Salesforce AI Research

**Keywords**  
medical world models, gait forecasting, human motion prediction, distribution shift, clinical gait analysis

**TL;DR**  
Taking half the movement predicted from normal walking improved forecasts in 146 of 202 recording groups, while estimating a weight from each window's recent past gave no clear added gain.

**Abstract**  
A gait model trained on typical walking can predict more movement than a new video supports. We ask whether recent observations reveal how much of its forecast to trust. Using the Gait Abnormality Video Dataset (GAVD), we fit each posture transition on 20 or 21 normal recording groups and forecast eight future samples of leg motion. We compare taking half its predicted displacement with estimating a separate weight from the preceding eight-sample forecast in the same window. Across 202 recording groups from seven other walking contexts, the fixed half reduced mean squared error by 15.6% relative to holding the last pose. It improved on persistence in 146 groups. The adaptive rule improved on the fixed half in 101 groups, with a mean gain of −0.38 thousandths of a squared torso length (95% interval [−2.25, 1.49]). Removing exercise recordings gave a similar result for adaptation. These exploratory findings identify a simple comparator for testing whether a medical observation model benefits from adapting to recent movement.
