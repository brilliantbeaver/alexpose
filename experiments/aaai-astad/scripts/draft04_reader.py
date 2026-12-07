"""Refresh the reader's index from the same paired estimates used in the paper."""
from pathlib import Path
from draft04_publication import BASE,PUB
from draft04_paper import summaries
from draft04_results_text import write_companion

def build():
    write_companion()
    report=summaries()
    findings=('Across 135 normal gait sequences from 28 recordings, the historical both-leg model trained with random hiding reduced grouped-gap mean squared error by **19.5%** relative to the own-leg correction. Training the same both-leg predictor on anatomical gaps reduced its error by a further **7.7%** (post hoc 95% interval, 6.4% to 9.0%, conditional on fixed fits). The scattered-gap gain was uncertain. Separately, 109 of 128 healthy laboratory participants had lower angle error with both-leg prediction.\n\n'
              +report['VIDEO_ABSTRACT']+' In the new laboratory test, both-leg repair and visible scoring reached 0.949 and 0.955 AUROC on 178 participants. Their paired difference was −0.006 (95% interval, −0.029 to 0.016). '
              'In the earlier experiment, adding a cross-leg score to a movement score gave AUROCs of 0.576 versus 0.694 on 90 focal recordings and 0.892 versus 0.958 in the laboratory. All 24 earlier outer timing checks failed prediction adequacy on their paired inputs.')
    t=(BASE/'scripts/draft04_sources/README-intro.md').read_text()
    (PUB/'README.md').write_text(t.replace('@@FINDINGS@@',findings))
if __name__=='__main__': build()
