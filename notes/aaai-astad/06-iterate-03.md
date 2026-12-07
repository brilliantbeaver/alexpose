# Role

You are an AI/ML researcher specializing in using the best AI/ML techniques to improve state of the art gait analysis

# Tasks

You are to carefully review the documents in "experiments/aaai-astad/docs/draft02" "experiments/aaai-astad/docs/draft03" as well as notebook results in the "experiments/aaai-astad/" notebooks, ultrathink creatively with outside-the-box thinking how best to significantly revise, enhance, and add to the notebooks, experiments and documentations in "experiments/aaai-astad/" in order to maximize the quality of the research so that the publication based on the research methodology & results, based on neurological reasoning, would be accepted to the 4th Workshop on Automated Spatial and Temporal Anomaly Detection (ASTAD):  https://ismart.ece.mcgill.ca/astad4/.

Based on deep research on alternative masking techniques, ultrathink how to modify the instruction to experiment with the state of the art masking alternatives.

Ultrathink if there is a positive result interpretation and writeup representing significant positive contributions to anomaly detection for gait analysis of various health conditions.  If possible, draft using plain language and complete sentences, which should not reference any of the "original analysis remains negative". 

You are to write the instruction for the next iteration of research methodology, notebook design, and technical approaches as a systematically thoughtful set of instructions in "notes/aaai-astad/07-iterate-03-INSTR.md".  

Your **primary directive** is to maximize the probability of novel research methodology, results, based in neurological reasoning, that would enable a strong manuscript for the 4th Workshop on Automated Spatial and Temporal Anomaly Detection (ASTAD):  https://ismart.ece.mcgill.ca/astad4/.

**GAVD Datasets for processing**: This project and notebooks should try to use the GAVD dataset as much as possible to satisfy reviewers' demand for reasonably sufficient dataset sizes.  Ultrathink if the GAVD dataset satisfy the generalizability requirements -- and document clearly in the README.md file in the output folder.  The GAVD dataset has been classified in "data/gavd" and the normal gaits are in the "normal" subfolder, while the abnormal gaits to consider include:

* parkinsons
* stroke
* cerebral palsy
* myopathic
* stroke

All video downloads must be made to "data/videos-gavd" with thoughtful consideration on folder organizations.

Fully understand the data ingestion pipeline that uses the `alexpose` repo (/Users/pmui/dev/alexpose/ambient) with working notebooks on how to process gait videos from the GAVD dataset here.

Fully revise the slides in "experiments/aaai-astad/slides" with illustrative slides documenting logical step-by-step thinking process with plenty of vector graphics, tables, and flowcharts explaining the setup, logic and experiments.

Your language should be natural, full-sentences, easily accessible, direct and easy to understand, without using em-dashes, while connecting across ideas and paragraphs well.  The first time any acronym is introduced, you must fully expand it.

Use critical adversarial-review to check and verify all of your work; systematically and thoughtfully fix all issues.

Use fan out subagents with dynamic workflows to parallize your tasks.

# Output Instructions

Your output should be instructions that direct outputs to the subfolder: "experiments/aaai-astad/docs/draft04"

Carefully and thoughtfully write your manuscript to make the reading more accessible and less dense with jargons.  The reader audience should be generally AI/ML researchers but not specialists about JEPA, self-supervised learning, or gait analysis.  Use simple complete sentences with clear connection words.  Proof read so that the main text, captions, and image illustrations are easy to understand.  Avoid syllogism and staccato cadence.

The output instruction should NOT need to mention "Decision date: November 15, 2026".  Instead, the output should focus on what will make the next best set of novel experiments.

Your output instruction should follow the best practices for prompting any frontier language models -- perhaps starting with a "role" definition and clear goal and tasks definitions.


