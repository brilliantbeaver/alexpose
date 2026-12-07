"""Generate editable scientific figures and a vector tutorial from the evidence."""
import json
import shutil
import textwrap
from pathlib import Path
from html import escape
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import joblib
from draft04_publication import BASE,PUB,EV,FOCAL,LABELS,evidence_tables,lab_summary,detection_folder
from aaai_gait.draft04_masks import evaluation_banks
from aaai_gait import draft04_lab as lab

TEAL='#057d79'; INK='#182e44'; ORANGE='#b0581e'; MUTED='#526679'; PALE='#d8e5e9'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'svg.fonttype':'none','svg.hashsalt':'astad4','pdf.fonttype':42,'axes.labelcolor':INK,'text.color':INK,'axes.edgecolor':MUTED,'xtick.color':MUTED,'ytick.color':MUTED,'axes.spines.top':False,'axes.spines.right':False})
slides=[]

def page(title,caption):
    fig=plt.figure(figsize=(12.8,7.2),facecolor='white')
    fig.text(.065,.925,title,fontsize=26,weight='bold',va='top')
    fig.text(.066,.12,textwrap.fill(caption,111),fontsize=13,va='top',color=MUTED,linespacing=1.35)
    slides.append((fig,title,caption))
    return fig

def chart(fig,box=(.12,.28,.80,.48)):
    return fig.add_axes(box)

def vector(fig,name,area=None):
    kwargs=dict(bbox_inches=area,pad_inches=.07)
    for fmt in ('svg','pdf'):
        fig.savefig(PUB/'figures'/f'{name}.{fmt}',**kwargs)

def fig_masks(fig,paper=False):
    banks=evaluation_banks()
    box=(.14,.34,.32,.43) if not paper else (.15,.33,.32,.54)
    for idx,(key,title) in enumerate([('grouped','Anatomical grouping'),('exchanged','Ankles and forefeet exchanged')]):
        bank=banks[key]; m=bank.hidden[0].reshape(8,16); c=bank.targets[0].reshape(8,16)
        a=fig.add_axes((box[0]+idx*.44,box[1],box[2],box[3]))
        colors=np.where(c,2,m.astype(int)).T
        a.pcolormesh(np.arange(9),np.arange(17),colors,cmap=ListedColormap(['#ffffff',PALE,TEAL]),vmin=0,vmax=2,edgecolors='#b4c3ca',linewidth=.45)
        a.set(ylim=(16,0),xlim=(0,8),xlabel='Time patch (four samples)')
        a.set_xticks(np.arange(8)+.5,range(1,9))
        labels=[f'{side} {name}' for name in ('shoulder','elbow','wrist','hip','knee','ankle','heel','forefoot') for side in ('L','R')]
        a.set_yticks(np.arange(16)+.5,labels if idx==0 else [],fontsize=6 if paper else 8)
        a.tick_params(axis='both',length=0)
        a.set_title(title,fontsize=12 if paper else 16,pad=8)
    fig.legend(handles=[Patch(color=TEAL,label='Scored core'),Patch(color=PALE,label='Other hidden tokens'),Patch(facecolor='white',edgecolor='#b4c3ca',label='Visible by design')],loc='lower center',bbox_to_anchor=(.52,.04 if paper else .19),frameon=False,ncol=3,fontsize=9 if paper else 12)

def fig_gain(fig,paper=False):
    d=pd.read_csv(EV/'prediction/archived_normal_losses.csv')
    a=chart(fig,(.13,.27,.82,.55) if not paper else (.19,.19,.77,.72))
    for c,(bank,kind) in enumerate([('E_leg','context'),('E_leg','policy'),('U','policy')]):
        u=d[(d.policy=='U')&(d.bank==bank)].set_index('source_id')
        v=d[(d.policy=='A')&(d.bank==bank)].set_index('source_id')
        diff=(u.loss_own-u.loss_both) if kind=='context' else (u.loss_both-v.loss_both)
        # Apply the same deterministic horizontal jitter to each recording in every comparison.
        diff=diff.sort_index()
        offsets=np.random.default_rng(42).permutation(np.linspace(-.15,.15,len(diff)))
        a.scatter(np.full(len(diff),c)+offsets,diff,s=17,alpha=.72,color=TEAL)
        a.scatter(c,diff.mean(),s=64,marker='D',color=ORANGE,zorder=4)
    a.axhline(0,color=INK,lw=1)
    a.set(xlim=(-.5,2.5),ylabel='Paired reduction in mean squared error\n(squared torso lengths)')
    a.set_xticks(range(3),['Both vs. own leg\nGrouped gaps','Anatomical vs. random\nGrouped gaps','Anatomical vs. random\nScattered gaps'])
    a.legend(handles=[Line2D([],[],marker='o',ls='',color=TEAL,label='One normal recording'),Line2D([],[],marker='D',ls='',color=ORANGE,label='Mean over 28 recordings')],loc='upper right',frameon=False,fontsize=9)

def training_effects(fig,paper=False):
    folder=EV/'prediction/full'
    data=pd.read_csv(folder/'new_paired_effects.csv')
    selected=['grouped','exchanged','scattered','grouped_minus_exchanged']
    a=chart(fig,(.30,.29,.64,.46) if not paper else (.32,.25,.64,.64))
    a.axvline(0,color=MUTED,linestyle='--',linewidth=1)
    for seed,offset,color,marker in [(42,-.12,TEAL,'o'),(1042,.12,ORANGE,'D')]:
        rows=data[data.seed.eq(seed)].set_index('contrast').loc[selected]
        x=rows.mse_difference.to_numpy()
        intervals=np.stack([x-rows.ci_low,rows.ci_high-x])
        a.errorbar(x,np.arange(len(selected))+offset,xerr=intervals,fmt=marker,color=color,
                   capsize=4,label=f'Training seed {seed}',linewidth=1.6,markersize=5)
    a.set_yticks(range(4),['Grouped gaps','Exchanged gaps','Scattered gaps','Grouped minus exchanged'])
    a.set_ylim(3.5,-.5)
    a.set_xlabel('Mean squared error, exchanged minus anatomical training\n(squared torso lengths)')
    a.grid(axis='x',color=PALE,linewidth=.5)
    a.legend(loc='lower center',bbox_to_anchor=(.5,1.03),frameon=False,ncol=2,fontsize=10)


def lab_example():
    local=BASE/'artifacts/draft04/laboratory'
    summary=lab_summary()
    roles=pd.read_csv(EV/'laboratory/participant_roles.csv').set_index('source_id')
    meta=pd.read_csv(local/'preparation/windows.csv')
    x=np.load(local/'preparation/angles.npy')
    # Choose the first stroke participant in archive order; select the middle gap a priori.
    k=meta[meta.label.eq('stroke')].index[0]
    pid=meta.loc[k,'source_id'];fold=roles.loc[pid,'outer_fold']
    models,_=joblib.load(local/summary['identity']/f'fold_{fold}.joblib')
    result=lab.repairs(x[[k]],0,8,models)
    return pid,result

def example_axes(fig,paper=False):
    pid,vals=lab_example()
    a=chart(fig,(.11,.29,.82,.49) if not paper else (.14,.22,.82,.69))
    t=np.arange(32)/15
    a.axvspan(8/15,15/15,color='#fff0dc')
    a.plot(t,vals['clean'][0,:,2],color=INK,lw=2,label='Originally measured')
    for method,color,label in [('both_A',TEAL,'Both-leg repair'),('interpolation',ORANGE,'Straight-line interpolation')]:
        a.plot(t[7:17],vals[method][0,7:17,2],color=color,linestyle='--' if method=='interpolation' else '-',marker='.',lw=2,label=label)
    a.set(xlabel='Time from window start (seconds)',ylabel='Left knee flexion (degrees)')
    a.legend(frameon=False,fontsize=10,loc='best')
    return pid

def lines(fig,items):
    for i,(label,content) in enumerate(items):
        y=.71-i*(.49/max(len(items)-1,1))
        fig.text(.08,y,label,va='center',fontsize=17,color=TEAL,weight='bold')
        fig.text(.36,y,textwrap.fill(content,57),va='center',fontsize=16,linespacing=1.25)

def table(fig,headers,rows):
    a=fig.add_axes([.065,.27,.875,.51]);a.axis('off')
    t=a.table(cellText=rows,colLabels=headers,cellLoc='left',colLoc='left',loc='center',bbox=[0,0,1,1])
    t.auto_set_font_size(False);t.set_fontsize(14)
    for (r,c),cell in t.get_celld().items():
        cell.visible_edges='B';cell.set_edgecolor('#aabac4');cell.set_linewidth(.7)
        if r==0:cell.set_text_props(weight='bold',color=TEAL)

def opening_ankle(fig):
    example=np.load(BASE/'artifacts/draft04/cohort/example.npz')
    ankle=example['normalized_window'][:,10,0]
    t=np.arange(len(ankle))/15
    visible=ankle.copy(); visible[8:16]=np.nan
    a=chart(fig,(.13,.27,.81,.49))
    a.axvspan(8/15,15/15,color='#fff0dc')
    a.plot(t,ankle,ls=':',lw=2,color=ORANGE,label='Answer reserved for checking')
    a.plot(t,visible,marker='o',ms=4,lw=2,color=TEAL,label='Visible input')
    a.set(xlabel='Time within one window (seconds)',ylabel='Left ankle horizontal position\n(torso lengths from pelvis)')
    a.legend(frameon=False,loc='best')
    return str(example['source_id'])


def funnel(fig):
    report=json.loads((detection_folder()/'seed_42/sequence_coverage.json').read_text())
    focal=next(r for r in report['endpoints'] if r['endpoint']=='focal')
    stage=next(r for r in focal['census'] if r['stage']=='common_support_combining_confirmed_duplicate_uploads')
    counts=json.loads((EV/'historical/sequence_counts.json').read_text())['counts']
    seq=stage['source_sequence_pairs']
    label='Current focal repair test'
    support=detection_folder()/'seed_42/sequence_contribution.csv'
    if support.is_file():
        m=pd.read_csv(support).query("endpoint=='focal' and admission=='common_recordings' and method=='visible' and binary_class=='both'").iloc[0]
        seq=int(m.finite_in_all_eight)
        label='Measurable in all eight gap scenarios'
    rows=[
        (1874,'Full catalogue','348 uploads'),
        (666,'Four focal conditions and normal walking','103 uploads'),
        (counts['focal']['sequences'],'Earlier focal analysis',f"{counts['focal']['recordings']} recordings"),
        (seq,label,f"{stage['recordings']} recording scores")]
    a=chart(fig,(.13,.30,.72,.51))
    for y,(n,label,detail) in enumerate(reversed(rows)):
        a.barh(y,n,color=TEAL if y==0 else INK,height=.32)
        a.text(0,y+.23,f'{label}  ·  {detail}',fontsize=13)
        a.text(n+35,y,f'{n:,} sequences',va='center',fontsize=13)
    a.set_xlim(0,2150);a.set_ylim(-.42,3.72);a.axis('off')
    fig.text(.13,.21,f"The earlier normal subset contained {counts['normal']['sequences']} sequences from {counts['normal']['recordings']} recordings.",fontsize=15,color=TEAL)



def flow(fig,inputs,outputs):
    a=fig.add_axes([.065,.29,.88,.51]);a.axis('off')
    for i,(left,right) in enumerate(zip(inputs,outputs)):
        y=.84-i*.36
        a.text(.015,y,left,va='center',fontsize=16,color=TEAL,weight='bold')
        a.annotate('',(.49,y),(.37,y),arrowprops=dict(arrowstyle='-|>',color=MUTED,lw=2,mutation_scale=20))
        a.text(.52,y,textwrap.fill(right,44),va='center',fontsize=15,linespacing=1.22)


def ranking_effects(fig,paper=False):
    folder=detection_folder()/'seed_42'
    f=pd.read_csv(folder/'paired_intervals.csv')
    f=f[(f.challenge=='leg')&(f.stratum=='all')&(f.metric=='score')&(f.endpoint=='focal')]
    choices=[('visible','Video · vs. visible'),('interpolation','Video · vs. interpolation'),('own_A','Video · vs. own-leg repair')]
    rows=[]
    for key,caption in choices:
        r=f[f.comparator.eq(key)]
        if len(r):
            v=r.iloc[0]
            rows.append((caption,v.difference,v.lower,v.upper))
    s=lab_summary()
    for caption,key in [('Laboratory · vs. visible','effect'),('Matched pairs · vs. visible','matched_effect')]:
        e=s[key]
        rows.append((caption,e['difference'],*e['interval']))
    a=chart(fig,(.34,.28,.59,.48) if not paper else (.42,.23,.53,.68))
    a.axvline(0,color=MUTED,ls='--',lw=1)
    for i,(lbl,estimate,low,high) in enumerate(rows):
        color=TEAL if i<3 else ORANGE
        a.errorbar(estimate,i,xerr=[[max(0,estimate-low)],[max(0,high-estimate)]],color=color,marker='o',capsize=4,lw=1.8)
    a.set_yticks(range(len(rows)),[r[0] for r in rows]);a.invert_yaxis()
    a.set_xlabel('Difference in AUROC (both-leg repair minus comparator)')
    a.grid(axis='x',color=PALE,lw=.5)


def reversal(fig):
    path=detection_folder()/'seed_42/changed_pairs.csv'
    if not path.exists():
        example_axes(fig);return
    score=pd.read_csv(path.parent/'recording_scores.csv')
    # Use the first adverse reversal in deterministic fold and recording order.
    a=chart(fig,(.17,.29,.67,.47))
    eligible=score[(score.challenge=='leg') & score.support & score.method.isin(['visible','both_A'])]
    key='recording_id' if 'recording_id' in eligible else 'source_id'
    wide=eligible.pivot(index=key,columns='method',values='score')
    meta=eligible.drop_duplicates(key).set_index(key)
    found=[]
    for fold,part in meta.groupby('outer_fold'):
        for pos in sorted(part[part.binary_label.eq(1)].index):
            if not any(c in part.loc[pos,'categories'].split('|') for c in FOCAL):continue
            for neg in sorted(part[part.binary_label.eq(0)].index):
                if wide.loc[pos,'visible']>wide.loc[neg,'visible'] and wide.loc[pos,'both_A']<wide.loc[neg,'both_A']:
                    found.append((fold,pos,neg));break
            if found:break
        if found:break
    if not found:
        a.text(.05,.5,'No adverse reversal in these supported fold pairs.',transform=a.transAxes);return
    fold,pos,neg=found[0]
    for k,c in [(pos,ORANGE),(neg,TEAL)]:
        a.plot([0,1],wide.loc[k,['visible','both_A']],color=c,lw=3,marker='o',ms=10,label=meta.loc[k,'categories']+' · '+str(k).removeprefix('recording:'))
    a.set_xlim(-.2,1.2);a.set_xticks([0,1],['Visible only','Both-leg repair'])
    a.set_ylabel('Movement distance (dimensionless)')
    a.legend(frameon=False,loc='best',fontsize=12)

def build():
    folder=PUB/'slides';folder.mkdir(exist_ok=True)
    for name,fn,size in [('paired_masks',fig_masks,(7.5,3.2)),('paired_losses',fig_gain,(7.5,3.35)),('angle_example',example_axes,(6.6,2.9))]:
        fig=plt.figure(figsize=size)
        fn(fig,True)
        vector(fig,name)
        plt.close(fig)
    f=page('What disappears when an ankle is hidden?', 'The shaded gap hides eight measured samples of a normal step. The dotted path is held back for checking. Breaks outside the shading are naturally missing observations and have no measured answer.')
    opening_ankle(f)
    f=page('Which gait sequences contribute evidence?', 'The Gait Abnormality in Video Dataset supplies these web sequences. The focal analyses use different window schedules. Each recording contributes one score, including confirmed copies.')
    funnel(f)
    f=page('Which joints disappear together?', 'Both grids hide 64 of 128 tokens. Swapping ankle and forefoot rows preserves the count for each joint type and time patch. The eight teal cells move with the mask. The measured trajectories stay in place.')
    fig_masks(f)
    f=page('What does the other leg add?', 'The prediction target is four measured samples of a single joint. All models share the pelvis reference and torso scale in video. The comparison measures the benefit of the fitted models.')
    flow(f,['Visible target leg','Baseline + own-leg context','Baseline + both-leg context'],['Predict four hidden samples with the retained ridge baseline.','Correct the baseline using additional same-leg movement summaries.','Correct the same baseline using the opposite leg at matched feature width.'])
    f=page('One recording receives one score', 'The fitted distance gives larger values to movement farther from the fitting normals. Each method sees the same eight scenarios, one for each combination of two sides and four gap starts.')
    flow(f,['32 samples in one window','Sequences in one recording','Eight gap scenarios'],['Four joints disappear on one side. Measure posture and excursion after each treatment.','Average descriptors within sequences, then across sequences. Apply the frozen movement distance.','Average the eight distances. Compare recordings within the same outer fold.'])
    f=page('Anatomical masks reduce error on grouped gaps', 'Each dot shows a difference in squared error for one of 28 normal recordings. Against random training, the middle column gives a 7.7% relative reduction (post hoc fixed-fit 95% interval, 6.4% to 9.0%).')
    fig_gain(f)
    if (EV/'prediction/full/new_paired_effects.csv').exists():
        f=page('Exchanging the sides of two joints changes the result',
               'With 27 normal recordings, negative values favor exchanged training. Bars give paired 95% intervals for each fixed fit. The last row compares training effects on the two matched sets of gaps.')
        training_effects(f)
        small=plt.figure(figsize=(7.5,3.5))
        training_effects(small,True);vector(small,'mask_training_effects');plt.close(small)
    tables=evidence_tables()
    if 'Recording gap challenge' in tables:
        draw=tables['Recording gap challenge']
        positive=draw[(draw.endpoint=='focal') & (draw.method=='both_A')].iloc[0]
        f=page('Does the repaired recording rank differently?', f'AUROC means area under the receiver operating characteristic curve. Bars give paired, fixed-fit 95% intervals for {int(positive.normal+positive.abnormal)} focal recordings, 178 laboratory participants or 45 matched pairs. Positive values favor repair.')
        ranking_effects(f)
        miniature=plt.figure(figsize=(7.3,3.25))
        ranking_effects(miniature,True); vector(miniature,'ranking_effects'); plt.close(miniature)
        f=page('How does repair rank the four video groups?', 'Each row compares one annotated group with the same normal recordings. Repair uses both legs. AUROC weights folds by their normal–abnormal pairs. Average precision (AP) depends on prevalence.')
        rows=[]
        for g in FOCAL:
            group=draw[draw.endpoint.eq(g)].set_index('method')
            if 'both_A' not in group.index:
                rows.append([g,'Unavailable','—','—','—','—']);continue
            b=group.loc['both_A']
            rows.append([g,f"{int(b.normal)} / {int(b.abnormal)}",f"{group.loc['visible','AUROC']:.3f}",f"{b.AUROC:.3f}",f"{b.AP:.3f}",f"{b.prevalence:.2f}"])
        table(f,['Folder','Normal / focal','Visible AUROC','Repair AUROC','Repair AP','Prevalence'],rows)
    f=page('The order of two recordings can reverse', 'The two lines follow the same normal and focal recordings. They form the first adverse reversal in fold and ID order. The focal recording ranks higher with visible input and lower after repair. This example was selected after scoring.')
    reversal(f)
    s=lab_summary()
    f=page('Independent laboratory test on 178 participants', 'The new test includes 128 healthy participants and 50 stroke survivors. Both-leg anatomical repair minus visible-only scoring gives −0.006 AUROC (fixed-fit 95% interval, −0.029 to 0.016). Walking speed remains a possible explanation for group differences.')
    table(f,['Treatment of the window','AUROC, 178 participants','AUROC, 45 matched pairs'],[[LABELS[m],f"{v['weighted_auroc']:.3f}",f"{s['matched_metrics'][m]['weighted_auroc']:.3f}"] for m,v in s['metrics'].items()])
    with PdfPages(folder/'tutorial.pdf',metadata={'Title':'Limits of Cross-Leg Reconstruction for Gait Anomaly Detection','Author':'Anonymous'}) as pdf:
        for i,(f,_,_) in enumerate(slides,1):
            pdf.savefig(f)
            f.savefig(folder/f'{i:02d}.svg')
            plt.close(f)
    active=BASE/'slides/tutorial.pdf'
    if (active.parent/'archive/draft03_accessible/tutorial.pdf').exists():
        tmp=active.with_suffix('.next.pdf')
        shutil.copy2(folder/'tutorial.pdf',tmp);tmp.replace(active)
    (folder/'tutorial.md').write_text('# Limits of Cross-Leg Reconstruction for Gait Anomaly Detection\n\n'+'\n\n'.join(f'## {t}\n\n![{t}]({i:02d}.svg)\n\n{c}' for i,(_,t,c) in enumerate(slides,1))+'\n')
    options = []
    items = []
    for i, (_, title, caption) in enumerate(slides, 1):
        options.append(f'<option value="{i}">{i}. {escape(title)}</option>')
        items.append(f'<section id="slide-{i}" aria-label="{escape(title)}">'
                     f'<img src="{i:02d}.svg" alt="{escape(title)}. {escape(caption)}">'
                     f'<details><summary>Read the caption</summary><p>{escape(caption)}</p></details></section>')
    viewer = (BASE/'scripts/draft04_sources/slide_viewer.html').read_text()
    (folder/'index.html').write_text(viewer.replace('@@OPTIONS@@', ''.join(options)).replace('@@PAGES@@', '\n'.join(items)))


if __name__=='__main__':
    build()
