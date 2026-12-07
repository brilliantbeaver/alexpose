"""Build both editable formats and the PDF from the experiment's frozen results."""
import json
import numpy as np
import os
import re
import shutil
import subprocess
import hashlib
from pathlib import Path
import pandas as pd
from draft04_publication import BASE,PUB,EV,FOCAL,LABELS,evidence_tables,read,detection_folder

def fmt(x):
    return f'{x:.3f}'.replace('-','−')

def latex_table(headers,rows,caption,label):
    lines=[r'\begin{table*}[t]',r'\centering',r'\begin{tabular}{l'+'r'*(len(headers)-1)+'}',r'\toprule',' & '.join(headers)+r' \\',r'\midrule']
    lines+=[' & '.join(row)+r' \\' for row in rows]
    lines += [r'\bottomrule',r'\end{tabular}',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\end{table*}']
    return '\n'.join(lines)

def summaries():
    text=dict(RANK_DENOM='the supported focal recordings', ABSTRACT_END='The effect of repair on recording-level detection depends on the observed ranking comparison.', VIDEO_ABSTRACT='The video repair estimate requires a common set of supported recordings in all eight scenarios.',
              VIDEO_COVERAGE='We screened the selected intervals for cuts, assistance and subject alignment before using them.',
              VIDEO_RESULTS='The complete recording endpoint requires aligned, screened intervals from each recording and a scored comparison on identical support. The earlier fusion comparison cannot supply that estimate.',
              NEW_PREDICTION='The exchanged-column control gives a matched test of whether the grouping learned from normal recordings depends on the geometry of the evaluation gap.',
              FINAL_SENTENCE='The laboratory repair comparison gives no evidence of improved participant ranking under the simulated gaps.')
    path=detection_folder()/'seed_42'
    pred=EV/'prediction'
    if (pred/'full/new_paired_effects.csv').exists():
        pred=pred/'full'
    if (pred/'new_paired_effects.csv').exists():
        t=pd.read_csv(pred/'new_paired_effects.csv')
        first=t[t.seed.eq(42)].set_index('contrast')
        value=first.loc['grouped']
        interaction=first.loc['grouped_minus_exchanged']
        second=t[(t.seed==1042)&(t.contrast=='grouped')].iloc[0]
        text['NEW_PREDICTION']=(
            f"The new mask comparison held gap size, timing and joint types constant. All three test sets had enough measured targets in the same {int(value.n_recordings)} normal recordings. "
            f"On grouped gaps, the mean squared error after exchanged-mask training minus the error after anatomical training was {value.mse_difference:.5f} squared torso lengths (fixed-fit 95% interval, {value.ci_low:.5f} to {value.ci_high:.5f}). "
            f"The corresponding difference was {first.loc['exchanged','mse_difference']:.5f} on exchanged gaps and {first.loc['scattered','mse_difference']:.5f} on scattered gaps. "
            f"Comparing the training effect across grouped and exchanged gaps gave a difference of {interaction.mse_difference:.5f} ({interaction.ci_low:.5f} to {interaction.ci_high:.5f}). "
            f"The grouped estimate was {second.mse_difference:.5f} on the second training draw. Negative values favor the exchanged masks.")
        selection=pd.read_csv(pred/'new_model_selection.csv')
        gate=selection[(selection.policy=='A') & selection.both_multiplier.eq(0)]
        other=selection[(selection.policy=='X') & selection.both_multiplier.eq(0)]
        text['NEW_PREDICTION']+=(f' Across both training draws, the inner-fold tests set the opposite-leg correction to zero in {len(gate)} of eight anatomical fits and {len(other)} of eight exchanged fits. These fallback decisions enter the reported means.')
        losses=pd.read_csv(pred/'new_normal_source_losses.csv')
        arms=losses.query("seed==42 and bank=='grouped'").pivot(index='source_id',columns='policy',values='loss_both').dropna()
        if all(k in arms for k in ('M','R','J','U')):
            text['NEW_PREDICTION']+=(f" On grouped targets, mean squared error was {arms.M.mean():.4f} after motion-weighted training and {arms.R.mean():.4f} after reassigning its masks across fitting normals. "
                f"Whole-joint and uniformly random training gave {arms.J.mean():.4f} and {arms.U.mean():.4f}, respectively. Each comparison used the same {len(arms)} normal recordings.")
    if not (path/'metrics.json').exists():
        return text
    reports={r['endpoint']:r for r in read(path/'metrics.json')}
    r=reports['focal']
    if 'both_A' not in r.get('metrics',{}):
        return text
    uv=r['metrics']['visible']['auroc']
    ba=r['metrics']['both_A']['auroc']
    all_intervals=pd.read_csv(path/'paired_intervals.csv')
    d=all_intervals.query("endpoint=='focal' and metric=='score' and challenge=='leg' and stratum=='all'")
    d=d[d.comparator.eq('visible')].iloc[0]
    n=r['admitted']
    seq_report=read(path/'sequence_coverage.json') if (path/'sequence_coverage.json').exists() else None
    if seq_report is None:raise ValueError('Recording results require the sequence denominator')
    focal_report=next(v for v in seq_report['endpoints'] if v['endpoint']=='focal')
    census=next(v for v in focal_report['census'] if v['stage']=='common_support_combining_confirmed_duplicate_uploads')
    nseq=census['source_sequence_pairs']
    support_file=path/'sequence_contribution.csv'
    if support_file.is_file():
        contribution=pd.read_csv(support_file)
        focal=contribution.query("endpoint=='focal' and admission=='common_recordings' and method=='visible' and binary_class=='both'").iloc[0]
        assert int(focal.scheduled_sequences)==nseq and int(focal.recordings)==n
        observed=int(focal.finite_in_all_eight)
        covered=(f"All {nseq} focal gait sequences supplied measurable movement in every gap scenario." if observed==nseq
                 else f"Of {nseq} gait sequences from the normal and four condition groups, {observed} supplied measurable movement in all eight gap scenarios.")
        a=f"{covered} Across {n} recording scores, both-leg repair changed the area under the receiver operating characteristic curve (AUROC) from {fmt(uv)} to {fmt(ba)} (paired difference {fmt(d.difference)}, 95% interval {fmt(d.lower)} to {fmt(d.upper)})."
    else:
        observed=None
        a=f"Across {nseq} focal gait sequences aggregated into {n} recordings, both-leg repair changed the area under the receiver operating characteristic curve (AUROC) from {fmt(uv)} to {fmt(ba)} (paired difference {fmt(d.difference)}, 95% interval {fmt(d.lower)} to {fmt(d.upper)})."
    text['RANK_DENOM']=(f'{n} recording scores from {nseq} scheduled gait sequences, of which {observed} supplied measurable movement in all eight scenarios' if observed is not None else f'{n} recording scores from {nseq} scheduled gait sequences')
    text['VIDEO_ABSTRACT']=a
    if d.upper < 0:
        text['ABSTRACT_END']='Although both legs helped predict hidden joints, filling the simulated gap reduced anomaly ranking for the recordings represented by the web gait sequences.'
    elif d.lower <= 0:
        text['ABSTRACT_END']='The opposite leg helped recover some hidden movements, while the ranking comparisons gave no clear advantage for filling the gap.'
    else:
        text['ABSTRACT_END']='Filling the gap improved ranking in the web gait sequences. The laboratory estimate remained uncertain.'
    text['VIDEO_COVERAGE']=('For the reduced-coverage comparison we selected one complete annotated interval per previously eligible recording, using a duration rule fixed before scoring. '
        f"The common focal comparison retained {r['normals']} normal and {r['abnormal']} focal abnormal recordings after review and scenario support checks. "
        'We grouped linked demonstrations before model selection. This can change the numbers of fitting, reference and test recordings in a fold from the historical split of 16, five and seven normals.')
    if path.parent.name=='full':
        text['VIDEO_COVERAGE']=(f"After screening the complete interval schedule and requiring support in all eight scenarios, the focal comparison included {nseq} gait sequences, {census['windows']:,} scheduled windows and {n} recording scores. "
        f"There were {r['normals']} normal and {r['abnormal']} abnormal recordings in {census['resampling_groups']} groups. We placed related demonstrations together and combined confirmed duplicate footage into a single score. A sensitivity retained one upload per duplicated recording.")
    def sensitivity(name):
        other=path.parent/f'seed_{name}/paired_intervals.csv'
        if not other.exists():return ''
        df=pd.read_csv(other)
        t=df.query("endpoint=='focal' and metric=='score' and challenge=='leg' and stratum=='all' and comparator=='visible'").iloc[0]
        return f' A second training draw gave {fmt(t.difference)} ({fmt(t.lower)} to {fmt(t.upper)}).'
    rows=[]
    for c in FOCAL+['focal','broad']:
        g=reports[c]
        m=g.get('metrics',{})
        if 'both_A' not in m:
            rows.append([c,str(g['normals']),str(g['abnormal'])]+['n/a']*4);continue
        rows.append([c.capitalize(),str(g['normals']),str(g['abnormal']),fmt(m['visible']['auroc']),fmt(m['both_A']['auroc']),fmt(m['both_A']['average_precision']),fmt(g['prevalence'])])
    eq=next((v for v in read(path/'equal_condition_mean.json') if v['method']=='both_A'),None)
    controls=', '.join(f'{LABELS[k].lower()} {fmt(r["metrics"][k]["auroc"])}' for k in ('clean','interpolation','own_A','both_X') if k in r['metrics'])
    text['VIDEO_RESULTS']=(f"The focal estimate used {n} recordings with observations in every scenario. Visible-only scoring reached {fmt(uv)}, and anatomical both-leg repair reached {fmt(ba)}. "
        f"Their difference was {fmt(d.difference)} (95% interval, {fmt(d.lower)} to {fmt(d.upper)})."+sensitivity(1042)+
        f" The other focal AUROCs were {controls}. Figure \\ref{{fig:ranks}} shows how the repair comparison changes with the choice of control. "+
        (f"Giving each of the four conditions equal weight gave a repair AUROC of {fmt(eq['auroc'])}." if eq else 'Some conditions lacked the support required for a four-fold average.')+
        '\n\n'+latex_table(['Endpoint','Normal','Abnormal','Visible AUROC','Repair AUROC','Repair AP','Prevalence'],rows,
        'Recording-level ranking on common observable support in all eight scenarios. Repair uses both legs and anatomical training. Average precision (AP) is averaged across the four folds. Each condition reuses the supported normal recordings. Focal includes the four named condition folders and broad includes all non-normal folders. Estimates refer to the reviewed intervals.','tab:video'))
    if path.parent.name=='full':
        lower_scope = []
        for other_root, description in [(EV/'detection/full_focal', 'Keeping only intervals with a focal-folder annotation'),
                                        (EV/'detection','Selecting one reviewed interval per upload')]:
            other = other_root/'seed_42'
            other_d = pd.read_csv(other/'paired_intervals.csv')
            v = other_d.query("endpoint=='focal' and challenge=='leg' and stratum=='all' and metric=='score' and comparator=='visible'").iloc[0]
            rr = next(t for t in read(other/'sequence_coverage.json')['endpoints'] if t['endpoint']=='focal')
            c = next(t for t in rr['census'] if t['stage']=='common_support_combining_confirmed_duplicate_uploads')
            lower_scope.append(f"{description} gave a difference of {fmt(v.difference)} ({fmt(v.lower)} to {fmt(v.upper)}) across {c['source_sequence_pairs']} scheduled sequences.")
        strict_folder = path/'clock_disjoint'
        strict = read(strict_folder/'summary.json')['results']
        strict_support = pd.read_csv(strict_folder/'sequence_contribution.csv')
        strict_observed = strict_support.query("endpoint=='focal' and admission=='common_recordings' and method=='visible' and binary_class=='both'").iloc[0]
        by_handling={row['copy_handling']:next(v for v in row['intervals'] if v['comparator']=='visible')
                     for row in strict if row['endpoint']=='focal'}
        v = by_handling['combined_copy_uploads']
        canon = by_handling['canonical_upload']
        lower_scope.append(f"Enforcing disjoint intervals on each upload's clock left {strict_observed.finite_in_all_eight} sequences with measurable movement in all eight scenarios. The strict paired difference was {fmt(v['difference'])} ({fmt(v['lower'])} to {fmt(v['upper'])}). Keeping one upload per confirmed copy group on this schedule gave {fmt(canon['difference'])} ({fmt(canon['lower'])} to {fmt(canon['upper'])}).")
        text['VIDEO_RESULTS']+='\n\n'+' '.join(lower_scope)
    rank_path=path/'all_ranking_metrics.csv'
    if rank_path.exists():
        ranks=pd.read_csv(rank_path)
        sub=ranks.query("stratum=='all' and endpoint=='focal' and challenge=='leg'")
        nuisance=sub[(sub.score=='score') & sub.method.str.contains('nuisance|view_missing',regex=True)]
        aux=[]
        if len(nuisance) and np.isfinite(nuisance.iloc[0].auroc):
            aux.append(f"A comparator using only view and observation availability reached {nuisance.iloc[0].auroc:.3f} AUROC on the same focal evaluation.")
        alt=sub[(sub.score=='available_score') & sub.method.eq('both_A')]
        if len(alt) and np.isfinite(alt.iloc[0].auroc):
            aux.append(f"Scoring only available descriptor dimensions gave an anatomical-repair AUROC of {alt.iloc[0].auroc:.3f}.")
        single=ranks.query("stratum=='all' and endpoint=='focal' and challenge=='ankle' and score=='score' and method=='both_A'")
        if len(single) and np.isfinite(single.iloc[0].auroc):
            aux.append(f"When only one ankle was hidden, this repair reached {single.iloc[0].auroc:.3f}.")
        natural=path/'natural_gap_summary.csv'
        if natural.exists():
            gaps=pd.read_csv(natural)
            aux.append(f"In the fitting normals, {int(gaps.exactly_eight_samples_all_four.sum())} of {int(gaps.natural_runs.sum())} natural gap runs had all four challenged joints missing for exactly eight samples. Natural gaps have no coordinate ground truth.")
        if path.parent.name=='full':
            footprint=read(EV/'detection/full_fit_gaps/natural_footprints.json')
            rows=[v for v in footprint['summaries'] if v['fold']=='unique_fit_sources' and v['footprint']=='four_distal_absent_with_torso_anchors_visible']
            n_exact=sum(v['eight_samples'] for v in rows)
            aux.append(f"Requiring all four hip and shoulder landmarks to stay visible left {n_exact} natural runs of that duration. The simulated gaps therefore provide limited evidence about occlusion as it occurs in practice.")
        if aux:
            text['VIDEO_RESULTS']+='\n\n'+' '.join(aux)
    scope = (f'The focal test included {nseq} gait sequences.' if observed is None or observed==nseq
             else f'In the focal test, {observed} of {nseq} gait sequences contributed measurements in every gap scenario.')
    text['FINAL_SENTENCE']=(f'{scope} Filling the gap changed recording-level AUROC by {fmt(d.difference)} (95% interval, {fmt(d.lower)} to {fmt(d.upper)}). Across 178 laboratory walking trials it changed participant-level AUROC by −0.006 (−0.029 to 0.016). Visible observations gave the higher ranking estimate in both settings. The intervals leave the direction and size of the effect uncertain.')
    return text

def build():
    work=BASE/'artifacts/draft04/publication'
    work.mkdir(parents=True,exist_ok=True)
    template=BASE/'scripts/draft04_sources/manuscript.md'
    md=template.read_text()
    for k,v in summaries().items(): md=md.replace('@@'+k+'@@',v)
    if '@@' in md or '—' in md:raise ValueError('Unresolved manuscript text')
    (PUB/'manuscript.md').write_text(md.replace('−','-'))
    env=os.environ.copy()
    # BasicTeX installations may keep the official font dependencies in a local tree.
    tex=env.get('AAAI_TEXMF_HOME')
    if tex:env.update(TEXMFHOME=tex,TEXMFVAR=env.get('AAAI_TEXMF_VAR','/tmp/aaai-texvar'),TEXMFCONFIG=env.get('AAAI_TEXMF_CONFIG','/tmp/aaai-texconfig'))
    for n in ('aaai2027.sty','aaai2027.bst'):
        if (PUB/n).read_bytes()!=(BASE/'docs/draft03/author_kit'/n).read_bytes():
            raise ValueError('Official AAAI kit changed')
    cmds=[['pandoc','manuscript.md','-f','markdown-auto_identifiers+raw_tex','-t','latex','--standalone','--natbib','--bibliography=references.bib','--template=template.tex','--wrap=none','-o','manuscript.tex']]
    for p in [PUB/'aaai2027.sty',PUB/'aaai2027.bst',PUB/'references.bib']:
        shutil.copy(p,work/p.name)
    if not (work/'figures').exists():(work/'figures').symlink_to(PUB/'figures',target_is_directory=True)
    pdf=['pdflatex','-interaction=nonstopmode','-halt-on-error','manuscript.tex']
    cmds.extend([pdf,['bibtex','manuscript'],pdf,pdf])
    for i,cmd in enumerate(cmds):
        if i==1:shutil.copy(PUB/'manuscript.tex',work/'manuscript.tex')
        with (work/f'{i}.log').open('w') as log:
            subprocess.run(cmd,cwd=PUB if i==0 else work,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    # Atomically replace the reader PDF after the final successful TeX pass.
    publish_pdf=PUB/'manuscript.build.pdf'
    shutil.copy(work/'manuscript.pdf',publish_pdf)
    publish_pdf.replace(PUB/'manuscript.pdf')
    log=(work/'manuscript.log').read_text()
    if 'undefined citations' in log or 'undefined references' in log: raise ValueError('Unresolved citation')
    record=dict(commands=cmds,kit_url='https://aaai.org/wp-content/uploads/2026/10/AuthorKit27.zip',files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [PUB/'manuscript.pdf',PUB/'manuscript.tex',PUB/'manuscript.md',PUB/'aaai2027.sty',PUB/'aaai2027.bst']})
    (EV/'paper_build.json').write_text(json.dumps(record,indent=2)+'\n')
    print(PUB/'manuscript.pdf')
if __name__=='__main__':
    build()
