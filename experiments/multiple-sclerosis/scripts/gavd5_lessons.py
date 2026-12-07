"""Canonical lesson text and runnable analyses for the five-condition GAVD study."""
from inspect import cleandoc
from textwrap import dedent


def M(text):
    return "markdown", cleandoc(text)


def C(text):
    return "code", dedent(text).strip()


SETUP = C("""
    from pathlib import Path
    import ast, json, subprocess, sys
    import numpy as np
    import pandas as pd
    from IPython.display import display

    here = Path.cwd().resolve()
    EXP = next(p for base in (here, *here.parents)
               for p in (base, base / 'experiments/multiple-sclerosis')
               if (p / 'scripts/gavd5_cohort.py').exists())
    ROOT = EXP.parents[1]
    DATA = EXP / 'artifacts/gavd5'
    MODELS = DATA / 'models'
    sys.path.insert(0, str(EXP / 'scripts'))
    sys.path.insert(0, str(EXP))
    from gavd5_figures import COLORS, INK, LABELS, NAMES, flow, plt, show, split_diagram, stick, teacher_student

    def table(name):
        return pd.read_csv(DATA / name)

    def run(script, *options):
        result = subprocess.run([sys.executable, str(EXP / 'scripts' / script), *options],
                                cwd=EXP, stdout=subprocess.PIPE, text=True, check=True)
        print(result.stdout.strip())
""")

COHORT = C("""
    cohort = table('cohort.csv')
    poses = table('poses_index.csv')
    joined = cohort.merge(poses[['seq','pose_eligible','pose_path','n_usable','n_sampled']],
                          on='seq', validate='one_to_one')
    ready = joined[joined.pose_eligible].copy()
    assert len(joined) == len(poses) == len(cohort)
    assert set(ready.label) == set(LABELS)
""")

RESULTS = C("""
    run('gavd5_models.py', '--verify')
    pred = table('models/predictions.csv')
""")

INTRO = M("""
    Run the notebooks in numerical order with the Python 3.12 environment described in the
    [study README](README.md). Each figure and table below is saved with the notebook.
    The [illustrated reading guide](docs/GAVD-five-condition-tutorial.md) connects the seven lessons.
""")

def inventory_lesson():
    return [
        M("""# 00 · Which walks belong in the experiment?

        A video may show several stretches of walking. GAVD gives each annotated stretch a sequence ID.
        We ask whether motion estimated from these stretches can predict the dataset label for a walk from
        a different source video. The source is our closest available grouping for a recording session.
        Different videos can still show the same person.

        We use the literal folders `normal`, `parkinsons`, `stroke`, `cerebral palsy`, and `myopathic`.
        Shuffling, left–right differences, movement across joints, and muscle weakness motivate looking at gait.
        The five training targets come directly from the folder annotations. GAVD supplies no per-clip measurement
        of shuffling, strength, or a clinical examination for this analysis. Camera angle alone can change the
        apparent length of a step."""),
        INTRO, SETUP,
        M("""## Count the inventory before choosing training rows

        Open each sequence CSV under the five folders once. Match its sequence and source IDs to the media
        manifest. The five large upstream CSVs under `source/` contain the same records before reorganization.
        Counting both copies would count a walk twice. The study starts with every sequence in the five folders.
        A mismatch with an expected count is evidence to investigate.

        The first column below records the counts in the study request. The next columns show what we found on disk.
        A verified clip has passed the earlier frame-by-frame comparison with the downloaded source. A clip can pass
        that comparison even when the online video seems to show the wrong scene. The original annotation-time
        video edition and frame rate are unknown, so a match to the retained file cannot settle every alignment question."""),
        C("""
        run('gavd5_cohort.py')
        cohort = table('cohort.csv')
        counts = table('cohort_counts.csv').set_index('label').loc[LABELS]
        display(counts)
        fig, ax = plt.subplots(figsize=(9,3.2))
        y = np.arange(len(counts))
        ax.barh(y, counts.annotation_sequences, color='#dce4ec', label='Annotated sequences')
        ax.barh(y, counts.media_eligible, color=[COLORS[c] for c in counts.index], height=.52)
        for i, r in enumerate(counts.itertuples()):
            ax.text(r.annotation_sequences+3, i, f'{r.media_eligible} / {r.annotation_sequences}', va='center')
        ax.set(yticks=y, yticklabels=[NAMES[c] for c in counts.index], xlim=(0,340),
               xlabel='Sequences   ·   colored = media eligible, gray = annotated', title='How many annotated walks have usable video?')
        ax.invert_yaxis()
        show(fig, 'cohort')
        """),
        M("""## Follow one row into a source video

        `seq` identifies a walk. `id` identifies its YouTube video and `url` records the source link.
        `frame_num` counts from one. A decoder counts from zero, so frame 377 is decoded index 376.
        Both ends of a listed range belong to the sequence. The code checks the frame list itself.
        `bbox` gives the annotated person's left edge, top edge, width and height in the annotation image.
        `vid_info` describes that image. `cam_view` describes the camera relative to the person.
        `dataset` is a broad gait category. `gait_pat` is the finer label used here. `gait_event` can be empty.
        An empty event gives us no evidence about when a foot struck the ground."""),
        C("""
        example = cohort[cohort.eligible].sort_values(['source_id','first_frame']).iloc[0]
        raw = pd.read_csv(ROOT / example.csv_path, keep_default_na=False).sort_values('frame_num')
        assert raw.seq.eq(example.seq).all() and raw.id.eq(example.source_id).all()
        display(raw.iloc[[0, -1]].T.rename(columns={raw.index[0]:'first',raw.index[-1]:'last'}))
        print('Local source:', example.video_path)
        print('CSV frames:', raw.frame_num.iloc[[0,-1]].tolist(), '→ decoded indices:',
              (raw.frame_num.iloc[[0,-1]] - 1).tolist(), '· annotation rows:', len(raw))
        """),
        M("""## A gallery of five annotated paths

        Each panel follows the center of one person's bounding box over the image. Pale points occur early and
        dark points occur late. Both axes run from zero to one image width or height. A trail may move because
        the camera follows the walker. It gives us a way to inspect an annotation in its own image coordinates."""),
        C("""
        fig, axes = plt.subplots(1,5,figsize=(11,2.6),sharex=True,sharey=True)
        links = []
        for label, ax in zip(LABELS, axes):
            r = cohort[(cohort.label==label) & cohort.eligible].sort_values('seq').iloc[0]
            seconds = int((r.first_frame-1)/r.decoded_fps)
            links.append((NAMES[label], r.seq, r.source_id, r.first_frame, r.url+f'&t={seconds}s'))
            seq = pd.read_csv(ROOT/r.csv_path).sort_values('frame_num')
            boxes = pd.DataFrame(seq.bbox.map(ast.literal_eval).tolist())
            x = (boxes.left+boxes.width/2)/r.annotation_width
            y = (boxes.top+boxes.height/2)/r.annotation_height
            ax.scatter(x,y,c=np.arange(len(x)),cmap='Blues',s=8)
            ax.set(xlim=(0,1),ylim=(1,0),title=NAMES[label],xlabel='Image x')
            ax.set_aspect('equal')
        from IPython.display import HTML
        gallery=pd.DataFrame(links,columns=['Label','Sequence','YouTube ID','First frame','Open near start'])
        display(HTML(gallery.to_html(index=False,render_links=True)))
        axes[0].set_ylabel('Image y')
        fig.tight_layout()
        show(fig)
        """),
        M("""## Put whole source videos into five groups

        The split uses one row per media-eligible source. Within each label it spreads the source IDs across
        five groups using a fixed shuffle seed of 42. A source with twenty sequences still gets one place in
        the split. During each round, four groups train the model and the fifth group supplies new videos for
        testing. The group assignment is frozen before pose quality checks. The training settings are fixed
        before scoring, so a separate tuning set is unnecessary for this particular comparison.

        Seventeen pairs of annotated sequence ranges overlap within three videos. A split by sequence could
        put the same frames on both sides. Keeping each source together prevents that specific error.
        The table counts source videos in each test group before pose checks."""),
        C("""
        folds = table('folds.csv')
        assert not folds.source_id.duplicated().any() and set(folds.fold)==set(range(1,6))
        display(pd.crosstab(folds.fold, folds.label)[LABELS])
        show(split_diagram(), 'folds')
        display(cohort.groupby('reason').agg(sequences=('seq','size'),sources=('source_id','nunique')))
        """),
        M("""**What carries forward.** The census has 666 sequences from 103 sources. Three unavailable videos
        account for nine missing sequences. A fourth source ends before the required last frame. Four normal
        sequences show an apparent source-reference mismatch. This leaves 652 sequences from 98 sources at
        the media gate. Lesson 01 tests whether their poses can be used.
        [Pinned dataset inventory](../../data/gavd/README.md) · [Video audit](../../data/videos-gavd/README.md) ·
        [Grouped validation](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)"""),
    ]


def pose_lesson():
    return [
        M("""# 01 · From a video frame to the intended person’s skeleton

        A walking video might include a therapist next to the walker. A pose detector can return a beautifully
        formed skeleton for the wrong person. This lesson connects each measured pose back to the source
        frame and the box drawn around the intended walker. We keep a reason whenever a walk drops out."""),
        SETUP,
        M("""## Read the source and protect the frame numbering

        For each run of consecutive annotated frames, sample approximately ten times per second using the
        recorded video rate. For example, a 30-frame-per-second video supplies about every third frame.
        Save the original one-based number, zero-based decoder index and decoded time. Several sequences can
        name the same frame. One detector result can serve both, but each sequence still uses its own box.

        Ambient’s image extractor returns up to 33 BlazePose landmarks in decoded image pixels. The build checks
        the fingerprints of the video, annotation files, landmark model, extractor and available raw pose cache.
        A matching cache permits replay of those image measurements. The cohort and quality decisions are built
        here. Running `scripts/gavd5_poses.py --from-video` repeats the image inference from local source videos."""),
        C("""
        run('gavd5_poses.py')
        """), COHORT,
        C(r"""
        show(flow([('Locate', 'CSV sequence ID\n+ source frame'),('Measure','33 image landmarks\n+ confidence'),
                   ('Match','Pelvis in the\nannotation box'),('Normalize','Center at hips\nscale by torso')]))
        """),
        M("""## Keep a pose only where the frame supports it

        Scale the annotation box to the decoded image. A change in aspect ratio above 5% makes this mapping
        uncertain. The hip midpoint must fall inside the box. Confidence must reach 0.5 at both hips and
        shoulders, and the distance between their midpoints must exceed one pixel. Subtract the hip midpoint
        from each visible joint and divide by that torso distance. One unit then means one projected torso length.
        Turning toward the camera changes this length. A joint outside the confidence gate keeps a missingness flag.

        A usable time point needs at least six supported joints among the twelve shoulders, elbows, wrists, hips,
        knees and ankles. A usable sequence needs eight such time points. Two stroke sources also failed a
        recorded person-identity review because of scene cuts or tracking switches. A hip inside the box alone
        cannot certify identity. The table accounts for the full census."""),
        C("""
        print('Sequence counts at each final disposition')
        display(pd.crosstab(poses.label, poses.reason.fillna('included')).reindex(LABELS))
        print('Frame observations, including any shared frames in different sequences')
        audit = json.loads((DATA/'poses_provenance.json').read_text())
        display(pd.Series(audit['gate_counts'], name='observations').to_frame())
        display(ready.groupby('label').agg(sequences=('seq','size'), sources=('source_id','nunique')).loc[LABELS])
        """),
        M("""## Look at five actual poses

        Each panel uses the middle usable observation of the first qualifying sequence by ID in the
        four training groups of round one, for that label. A colored line joins two observed landmarks.
        Gaps show missing endpoints. The stick figures preserve the projected body geometry of those frames.
        One chosen frame cannot describe everyone with that annotation."""),
        C("""
        fig, axes = plt.subplots(1,5,figsize=(10,3.4))
        examples=[]
        for label, ax in zip(LABELS,axes):
            row = ready[(ready.label==label) & (ready.fold!=1)].sort_values('seq').iloc[0]
            with np.load(ROOT/row.pose_path) as p:
                good = np.flatnonzero(p['usable'])
                t = good[len(good)//2]
                stick(ax,p['relative_xy'][t],p['valid'][t],COLORS[label])
                examples.append([NAMES[label],row.source_id,row.seq,int(p['frame_numbers'][t]),
                                 int(p['decoded_indexes'][t]),round(float(p['timestamp_seconds'][t]),3)])
                ax.set_title(NAMES[label],fontsize=11)
        fig.tight_layout()
        show(fig, 'poses')
        display(pd.DataFrame(examples,columns=['Label','Source','Sequence','CSV frame','Decode index','Time (s)']))
        """),
        M("""**Read the losses as part of the result.** Short or hard-to-track walks can be lost more often in one
        category than another. The final scores describe the walks that survived this procedure. Inspect the
        exact [pose dispositions](artifacts/gavd5/poses_index.csv) and the
        [source identity review](../aaai-worldmodels/docs/source_exclusions.json) before interpreting a difference."""),
    ]


def token_lesson():
    return [
        M("""# 02 · Turn a walk into joint-and-time tokens

        Short walks and long walks contain different numbers of poses. Our models need comparable inputs.
        We place 16 marks evenly between the first and last decoded sample time and pick the nearest saved
        observation for each mark. This promises coverage across a clip's span. It sacrifices the absolute
        duration of a step and can miss brief motions. Sixteen marks in a long clip are farther apart in
        real time than sixteen marks in a short clip."""),
        SETUP, COHORT,
        M("""## Follow a real training walk onto the time grid

        The example comes from a normal sequence outside the first test group. Each selected position has
        33 BlazePose joints and three numbers per joint, horizontal position, vertical position and confidence.
        Coordinates use the hip center and projected torso scale from lesson 01. An invalid joint becomes
        (0, 0, 0). An observed joint at the origin still has positive confidence. The last two columns let
        you see when the hip and torso checks supported a frame and which source frame it came from."""),
        C("""
        from gavd5_models import sample_positions, read_sequence
        row = ready[(ready.fold != 1) & (ready.label == 'normal')].sort_values('seq').iloc[0]
        path = ROOT / row.pose_path
        tensor, angles, coverage = read_sequence(path)
        with np.load(path) as p:
            idx = sample_positions(p['timestamp_seconds'])
            display(pd.DataFrame({'position':range(16),'block':np.arange(16)//4,
                                  'decoded seconds':p['timestamp_seconds'][idx].round(3),
                                  'usable':p['usable'][idx],'CSV frame':p['frame_numbers'][idx]}))
        print(row.seq, row.source_id, '· tensor shape', tensor.shape, '·', coverage)
        """),
        M("""## Pack four times for one joint into one token

        Four consecutive grid positions give 12 input numbers for one joint. A learned linear map turns those
        numbers into 32 features. The code adds learned joint and time-block identifiers so the network can
        distinguish a left knee early in a clip from a right wrist later in the clip. Four blocks times
        33 joints gives 132 tokens. Here we inspect the twelve numbers behind the first left-knee token
        (BlazePose joint 25)."""),
        C("""
        display(pd.DataFrame(tensor[:4,25],columns=['left knee x','left knee y','confidence']))
        print('Joint/time tokens:', tensor.shape[0]//4 * tensor.shape[1])
        """),
        M("""## Hide part of a limb over time

        A learning mask deliberately hides selected tokens from the student. Detector missingness describes
        something different, namely whether the video supported a measurement. The mask sampler chooses
        connected groups such as a leg or the trunk and covers short stretches of time. It aims to hide
        about 60% of tokens and gives extra sampling weight to regions containing shoulders or leg joints.
        The exact fraction varies. A fresh draw changes which parts the model must predict.

        Read each grid left to right through the four time blocks, and top to bottom through the
        BlazePose joint indices. Each row names a single joint. Both draws use the same token layout."""),
        C("""
        from matplotlib.colors import ListedColormap
        from sjepa.masking_v2 import sample_target_mask
        rng = np.random.default_rng(20261206)
        fig, axes = plt.subplots(1,2,figsize=(8,4),sharey=True)
        for i,ax in enumerate(axes):
            mask = sample_target_mask(33,4,rng).reshape(4,33)
            ax.pcolormesh(np.arange(5)-.5,np.arange(34)-.5,mask.T,shading='flat',
                          cmap=ListedColormap(['#a6ded9','#843a89']),vmin=0,vmax=1)
            ax.set_ylim(32.5,-.5)
            ax.set(xticks=range(4),xticklabels=range(1,5),yticks=[0,11,16,23,25,32],
                   title=f'Draw {i+1} · {mask.sum()} hidden',xlabel='Time block')
        axes[0].set_ylabel('BlazePose joint index')
        fig.suptitle('Purple = prediction target     ·     Teal = visible context',weight='bold')
        fig.tight_layout()
        show(fig, 'mask')
        """),
        M("""## What evidence survives the sixteen-position grid?

        Counting selected usable times tests a weakness of the fixed-size input. A walk can pass the
        eight-frame rule on its full 10 Hz sequence and still have few reliable poses on the 16-point
        grid. The table also counts walks that reuse an original frame. This audit uses the same sampling
        function as both classifiers. We retain the predeclared inclusion rule across all methods."""),
        C("""
        grid_rows = []
        for r in ready.itertuples():
            with np.load(ROOT/r.pose_path) as p:
                idx = sample_positions(p['timestamp_seconds'])
                grid_rows.append((r.label, len(set(idx)), len(set(idx[p['usable'][idx]]))))
        grid = pd.DataFrame(grid_rows,columns=['label','distinct_times','distinct_usable'])
        audit = grid.assign(reused=grid.distinct_times.lt(16), few=grid.distinct_usable.lt(2))
        display(audit.groupby('label').agg(sequences=('label','size'),reused_times=('reused','sum'),
                                           below_two_usable=('few','sum'),minimum_usable=('distinct_usable','min')).loc[LABELS])
        """),
        M("""**Before moving on.** A joint's confidence and the gaps around it can themselves predict a label
        if filming conditions differ. The capstone includes a model that receives visibility alone. Its
        performance helps us ask how much of a classification result might be available without motion geometry."""),
    ]


def training_lesson():
    return [
        M("""# 03 · Learn to predict hidden motion on normal training walks

        Can a model learn a representation of a walk by practicing with hidden pieces? S-JEPA is a
        skeleton joint-embedding predictive architecture. Its practice task is to predict a hidden
        numerical description of the skeleton. A separate classifier will learn to predict the five GAVD
        labels. We begin each fold with a new, randomly initialized model and restrict the first four
        passes to the normal-labeled training sequences. The label tells us which walks enter this stage."""),
        SETUP,
        M("""## Two views of the same real input

        The student receives a slightly shifted, scaled and rotated version of the walk with joint-time
        tokens hidden. The teacher sees all input tokens of the original walk, including any recorded
        missing joints. Its numerical descriptions provide a target at each hidden position. The teacher's
        weights move 5% of the way toward the student's updated weights at each training step. This gives
        a gradually changing target. There is no target-label gradient through the teacher.

        Both encoder and predictor use one transformer layer with a width of 32. Attention lets a token
        combine information from other visible positions. A centered, sharpened target distribution emphasizes
        differences across its feature coordinates. The student incurs cross-entropy loss where its predictions
        disagree with that distribution at hidden positions. A lower training loss means better agreement on
        that practice task. Its meaning for unseen labels must be measured separately."""),
        C("""
        show(teacher_student(), 'teacher')
        """),
        M("""## Run the complete, fixed protocol

        The cell below fits all five rounds. It also runs the next stage, the linear classifiers and the
        comparison models so that all methods use the same held-out rows. Lessons 04–06 check and analyze
        these same fits. Each pretraining epoch visits every normal training sequence once in shuffled
        batches of up to 16. Each fold uses AdamW with a learning rate of 0.001. The held-out source IDs
        take no part in pretraining, augmentation, scaling, or supervised fitting. There is no early
        stopping or search across the five test scores."""),
        C("""
        run('gavd5_models.py')
        """), COHORT,
        C("""
        h = table('models/history.csv')
        pre = h[h.stage.eq('normal_pretrained')]
        held = ready[ready.fold.eq(1)]
        train_normal = ready[ready.fold.ne(1) & ready.label.eq('normal')]
        assert set(held.source_id).isdisjoint(train_normal.source_id)
        print('Round 1 normal training set:',len(train_normal),'sequences from',train_normal.source_id.nunique(),'sources.')
        display(pre.groupby('fold').agg(normal_sequences=('n_train','first'),normal_sources=('n_sources','first'),
                                        epochs=('epoch','max'),batches_per_epoch=('steps','first'),
                                        first_loss=('loss','first'),last_loss=('loss','last')).round(3))
        fig,ax=plt.subplots(figsize=(8,3.5))
        for fold, group in pre.groupby('fold'):
            ax.plot(group.epoch,group.masked_ce,marker='o',label=f'Round {fold}')
        ax.set(xticks=[1,2,3,4],xlabel='Pass through normal training sequences',
               ylabel='Mean hidden-feature loss',title='Agreement with the teacher during pretraining')
        ax.legend(ncol=5,fontsize=8)
        show(fig,'training')
        """),
        M("""## Inspect the mask actually used in training

        The record below comes from the first training batch of round one. Each row in the summary counts
        how many of the 33 joint tokens were prediction targets in that block. Verifying its sequence ID
        against the training membership ties the diagram in lesson 02 to a real optimization step."""),
        C("""
        first_mask = table('models/mask.csv')
        assert set(first_mask.seq).issubset(train_normal.seq)
        print('Training sequence:',first_mask.seq.iloc[0])
        display(first_mask.groupby('time_block').target.agg(hidden='sum',total='size'))
        """),
        M("""**What the curve can establish.** The loss measures agreement with a moving teacher.
        Even a representation with little information about gait could become easier to predict.
        Next we examine how much the learned features vary across walks and whether a classifier can read the labels."""),
    ]


def adaptation_lesson():
    return [
        M("""# 04 · Continue learning on all five training conditions

        Once the student has practiced on the normal training walks, it takes six more passes through all
        eligible walks in its four training groups. This stage changes both the data mix and the loss.
        The comparison between stages measures the effect of the whole procedure. It cannot isolate the
        contribution of a single change."""),
        SETUP, RESULTS,
        M("""## Encourage two views of one walk to agree

        Create two slightly different 2D views of the same skeleton with rotation, translation and scaling.
        The same transform applies throughout each view. The sides of the body retain their identities.
        Hidden-feature prediction continues during this stage. We also apply VICReg to the student's pooled
        features from the two complete augmented inputs. Its invariance term rewards agreement for the two
        views of a sequence. Its variance term discourages every sequence from receiving the same feature
        value. Its covariance term discourages different feature coordinates from repeating each other.
        The total loss adds 0.1 times this auxiliary loss to the hidden-feature loss.

        We average the complete teacher output over all 132 tokens to give each sequence a 32-number
        description. At each stage we freeze the encoder, fit a scaler and fit logistic regression using
        only that fold's training sequences and their five labels. The scaler and classifier give equal
        total weight to each class and to each source within a class. The label-free practice stages
        visit individual sequences once per epoch, so sources with more sequences contribute more updates."""),
        C("""
        h = table('models/history.csv')
        adapt = h[h.stage.eq('adapted')]
        display(adapt.groupby('fold').agg(sequences=('n_train','first'),sources=('n_sources','first'),
                                         epochs=('epoch','max'),last_masked_loss=('masked_ce','last'),
                                         last_vicreg=('vicreg','last')).round(3))
        sample = adapt.query('fold==1')
        fig,ax=plt.subplots(figsize=(8,3.6))
        ax.stackplot(sample.epoch,sample.masked_ce,.1*sample.vicreg,
                     labels=['Hidden-feature prediction','0.1 × VICReg'],colors=['#087f79','#d3882d'])
        ax.set(xticks=range(1,7),xlabel='Pass through all five training labels',ylabel='Mean training loss',
               title='How the two loss terms contribute in round one')
        ax.legend()
        show(fig)
        """),
        M("""## Check for features that have become nearly constant

        The standard deviation measures how much a feature coordinate varies across training sequences.
        We average it over 32 coordinates. Effective rank summarizes how broadly variation is spread
        across directions in feature space. For example, if all change occurred along one direction,
        the effective rank would be one. These are training diagnostics for untrained, normal-pretrained
        and adapted encoders. They cannot establish label accuracy."""),
        C("""
        d=table('models/diagnostics.csv')
        order=['untrained','normal_pretrained','adapted']
        display(d.pivot(index='fold',columns='stage',values='effective_rank')[order].round(2))
        display(d.pivot(index='fold',columns='stage',values='embedding_std')[order].round(3))
        """),
        M("""**How to interpret the stages.** The randomly initialized encoder also gets a trained linear
        classifier. This tests how much class information a simple readout can extract before the encoder
        learns from gait. No stage is chosen after inspecting its test score. The adapted model is the
        declared comparison against the Random Forest in lesson 06."""),
    ]


def representation_lesson():
    return [
        M("""# 05 · What can we see in a map of learned features?

        The adapted teacher gives each walk 32 numbers. No page can show all 32 axes at once.
        Principal component analysis (PCA) finds directions along which the training descriptions
        vary the most. We use the top two directions as a map. A point is one sequence.
        Nearby points have similar coordinates on this map, but could still differ along a hidden axis."""),
        SETUP, RESULTS, COHORT,
        M("""## Draw one map and place new walks on the same axes

        The round-one projection fits its center and axes using only training descriptions. It then places
        the held-out descriptions on those same axes. Color comes from the GAVD label and is added after
        the coordinates are computed. We use round one because its ID was fixed in advance. Each round trains
        a different encoder, so coordinates from several rounds cannot simply be stacked on one map."""),
        C("""
        pc = table('models/projection.csv')
        train, held = pc[pc.split.eq('train')], pc[pc.split.eq('test')]
        assert set(train.source_id).isdisjoint(held.source_id)
        assert set(held.seq) == set(ready.loc[ready.fold==1,'seq'])
        fig, axes = plt.subplots(1,2,figsize=(10,4),sharex=True,sharey=True)
        for ax,(title,data) in zip(axes,[('Training walks',train),('Held-out walks',held)]):
            for label in LABELS:
                group = data[data.label.eq(label)]
                ax.scatter(group.pc1,group.pc2,c=COLORS[label],s=17,alpha=.67,label=NAMES[label])
            ax.set(title=f'{title} · {len(data)} sequences',xlabel=f'Component 1 ({pc.explained_1.iloc[0]:.1%})')
        axes[0].set_ylabel(f'Component 2 ({pc.explained_2.iloc[0]:.1%})')
        handles, labels = axes[1].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',ncol=5,frameon=False)
        fig.tight_layout(rect=(0,.10,1,1))
        show(fig,'projection')
        print('Share of training variation in the visible plane:',
              f'{(pc.explained_1+pc.explained_2).iloc[0]:.1%}')
        display(pd.crosstab(pc.label,pc.split).reindex(LABELS))
        """),
        M("""## A recording can leave its own signature

        Two walks from one recording often share camera view, lighting and clothing. To see why this matters,
        compare the pairwise map distances among training walks with the same dataset label. Within each class,
        put pairs from the same source in one column and pairs from different sources in the other.
        This is a description of this map. A source with many walks contributes many pairs, and many of those
        pairs reuse a walk. Counting them as independent people would exaggerate the evidence."""),
        C("""
        from scipy.spatial.distance import pdist
        distances=[]
        for label, group in train.groupby('label'):
            a,b = np.triu_indices(len(group), k=1)
            same = group.source_id.to_numpy()[a] == group.source_id.to_numpy()[b]
            d = pdist(group[['pc1','pc2']])
            for flag, name in [(True,'same source'),(False,'different source')]:
                values = d[same==flag]
                distances.append([label,name,len(values),np.median(values) if len(values) else np.nan])
        pairs = pd.DataFrame(distances,columns=['label','pair type','pairs','median map distance'])
        display(pairs.pivot(index='label',columns='pair type',values='median map distance').reindex(LABELS).round(2))
        """),
        M("""**Read the overlap.** Colors mix in both panels. These two axes display some of the variation
        that survived training. They give no estimate of a person's condition. The capstone tests the full
        32-dimensional representation on sequences from all five held-out groups."""),
    ]


def capstone_lesson():
    return [
        M("""# 06 · Which model predicts the five labels in unfamiliar videos?

        We compare the adapted skeleton encoder and its classifier with a Random Forest that uses
        explicit joint-angle features. Both methods see the same 16 time positions and the same source
        partitions. The prediction unit is one eligible sequence. Our main score gives each condition
        equal importance and each video the same weight within its condition."""),
        SETUP, RESULTS, COHORT,
        M("""## Give the forest a measurement it can split on

        A projected elbow angle uses a shoulder, elbow and wrist. The elbow is the vertex. The script
        measures left and right shoulders, elbows, hips and knees. For each of the eight angles it records
        the mean, standard deviation, 10th percentile and 90th percentile across available time positions.
        Four additional features measure average simultaneous left–right differences. That makes 36 features.
        Camera view can make equivalent physical motions have different projected angles.

        In each round, training-column medians fill missing angle summaries. The forest grows 200 trees,
        each limited to depth eight. The final class follows the largest average class probability across
        trees. Supervised training weights give each condition equal total weight and each of its source
        videos equal total weight. The visibility control applies the same forest settings to mean landmark
        confidence. The majority control always predicts the most frequent training-sequence label."""),
        C("""
        f = table('models/features.csv')
        example = f[(f.fold!=1)&f.label.eq('normal')].iloc[0]
        display(example[['seq','source_id','left_knee_mean','left_knee_std','left_knee_q10',
                         'left_knee_q90','knee_mean_absolute_asymmetry']].to_frame('One training walk'))
        check = pred.groupby('model').agg(predictions=('seq','size'),unique_sequences=('seq','nunique'),
                                         sources=('source_id','nunique'),folds=('fold','nunique'))
        assert (check.predictions == len(ready)).all() and (check.unique_sequences == len(ready)).all()
        assert not pred.duplicated(['seq','model']).any()
        assert pred.groupby('source_id').fold.nunique().max() == 1
        display(check)
        """),
        M("""## Read three scores with different denominators

        Accuracy counts every correctly labeled sequence once. Macro-F1 gives each of the five labels
        equal weight after combining precision (how many of its predictions were right) with recall
        (how many of its walks were found). Both can give a long source with many sequences considerable weight.

        For the primary score, first find the fraction correct within each source. Average the source
        fractions within each label and average the five label results. A label with nine source videos
        gets the same total weight as one with thirty. This is a recall averaged over labels and sources.
        It describes sequence classification with balanced weighting. No majority vote is taken across
        a video's predictions. We pool each source's one held-out appearance across the five rounds."""),
        C("""
        names={'majority':'Majority label','visibility_rf':'Visibility-only forest','untrained':'Random encoder + probe',
               'normal_pretrained':'Normal-pretrained + probe','adapted':'Adapted S-JEPA + probe','rf':'Joint-angle forest'}
        metrics = table('models/metrics.csv').set_index('model').loc[list(names)]
        intervals = table('models/intervals.csv').set_index('comparison')
        display(metrics[['accuracy','macro_f1','sequence_macro_recall','source_macro_recall']].rename(index=names).round(3))
        fig,ax=plt.subplots(figsize=(9,4))
        y=np.arange(len(metrics))
        ax.barh(y,100*metrics.source_macro_recall,color=['#aab6bf','#44739e','#ad75b1','#8163a1','#8e387e','#007f77'])
        for i,method in enumerate(metrics.index):
            v=100*metrics.loc[method,'source_macro_recall']
            endpoint=v
            if method in ['rf','adapted']:
                ci=100*intervals.loc[method]
                ax.errorbar(v,i,xerr=[[v-ci.lower],[ci.upper-v]],fmt='none',color=INK,capsize=4)
                endpoint=ci.upper
            ax.text(endpoint+.6,i,f'{v:.1f}%',va='center')
        ax.set(yticks=y,yticklabels=[names[m] for m in metrics.index],xlim=(0,50),
               xlabel='Source-balanced macro recall (%)',title='Held-out performance across five labels')
        ax.invert_yaxis()
        show(fig,'comparison')
        """),
        M("""## Find errors a single average hides

        Each row below is a GAVD label. Each column is a model prediction. The printed numbers are
        counts of sequences. The color measures the fraction of that row in the cell, which makes the
        common normal label and rarer labels readable on one scale. Correct answers form the diagonal.
        For example, the forest called 19 of 62 stroke-labeled sequences stroke and called 18 normal.
        The adjoining source table answers a different question by giving equal weight to each recording."""),
        C("""
        details = table('models/per_class.csv')
        compare = details[details.model.isin(['rf','adapted'])]
        a = compare[compare.model.eq('rf')].set_index('label')[['n_sequences','n_sources']]
        display(a.join(compare.pivot(index='label',columns='model',values='source_recall')).loc[LABELS].round(3))
        fig,axes=plt.subplots(1,2,figsize=(11,4.9),layout='constrained')
        for ax,method in zip(axes,['rf','adapted']):
            p = pred[pred.model.eq(method)]
            n = pd.crosstab(p.label,p.predicted).reindex(index=LABELS,columns=LABELS,fill_value=0)
            frac = n.div(n.sum(axis=1),axis=0).to_numpy()
            im = ax.pcolormesh(np.arange(6)-.5,np.arange(6)-.5,frac,shading='flat',cmap='PuBuGn',vmin=0,vmax=1)
            ax.set_ylim(4.5,-.5)
            ax.set_aspect('equal')
            for i,j in np.ndindex(n.shape):
                ax.text(j,i,int(n.iloc[i,j]),ha='center',va='center',color='white' if frac[i,j]>.58 else INK)
            ax.set(xticks=range(5),xticklabels=[NAMES[c] for c in LABELS],yticks=range(5),
                   yticklabels=[NAMES[c] for c in LABELS],xlabel='Predicted label',title=names[method])
            ax.tick_params(axis='x',labelrotation=33)
        axes[0].set_ylabel('GAVD label')
        colorscale = fig.colorbar(im,ax=axes,label='Fraction within each GAVD label',shrink=.75)
        colorscale.solids.set_rasterized(False)
        show(fig,'confusion')
        """),
        M("""## Estimate the uncertainty in the paired difference

        Keep the same held-out prediction from each method. Within every label, draw source IDs with
        replacement until there are as many draws as original sources. Take all predictions from each drawn
        source together. Calculate the adapted model’s score minus the forest's score using exactly the
        same draw. Repeat 2,000 times. The 2.5th and 97.5th percentiles give a paired 95% bootstrap interval.
        The absolute-score intervals in the chart use those same draws.

        This interval measures sensitivity to which observed videos contribute, conditional on the fitted
        predictions. Some cross-validation training sets overlap. Treating the five fold scores as five
        independent experiments would give misleading precision. The interval does not include uncertainty
        from sampling a new patient population, changing cameras, or running a new training study."""),
        C("""
        by_fold=table('models/fold_metrics.csv')
        display(by_fold[by_fold.model.isin(['rf','adapted'])].pivot(index='fold',columns='model',
                        values='source_macro_recall').round(3))
        display((100*intervals[['estimate','lower','upper']]).round(2).rename(
            columns={'estimate':'Estimate × 100','lower':'95% lower × 100','upper':'95% upper × 100'}))
        delta=intervals.loc['adapted_minus_rf']
        print(f'Adapted minus forest: {100*delta.estimate:.2f} percentage points '
              f'(paired 95% interval {100*delta.lower:.2f} to {100*delta.upper:.2f}).')
        """),
        M("""## Change the fold assignment and refit

        After the primary analysis, we checked how much the result depended on the choice of source groups.
        Two additional shuffles use seeds 43 and 44. Each starts with the same media-eligible sources, carries
        the assignments through the same quality gates and refits the same models. Each sequence again gets
        one held-out prediction per method in each repeat. These fits reuse the original recordings. Compare
        their differences side by side without treating the repeated predictions as new participants."""),
        C("""
        run('gavd5_repeat.py')
        repeats=table('robustness/summary.csv').set_index('split_seed')
        display(repeats[['analysis','n_sequences','n_sources']].join(
            (100*repeats[['rf','adapted','adapted_minus_rf']]).round(2)).rename(
            columns={'rf':'Forest (%)','adapted':'Adapted (%)','adapted_minus_rf':'Difference (points)'}))
        """),
        M("""## Conclusions and next experiments

        In the primary split, the angle-based forest scored 33.6% and the adapted encoder scored 25.4%.
        The forest led by 8.2 percentage points. Its paired conditional interval excludes zero by a small
        margin. The forest also led in both alternative partitions, by 8.3 and 9.3 points. The visibility-only forest reached 26.7%, while a trained probe on a randomly initialized
        encoder reached 30.0%. This run gives little evidence that the compact learned representation
        improved recognition. The visibility result also makes recording conditions and missing landmarks
        plausible contributors to the scores.

        A next experiment could match camera views within labels, recruit new independently identified people
        from other recording sites, or compare fixed-duration windows with this relative-time grid. Set those
        decisions before viewing new test predictions. To test a proposed relationship to step length or
        strength, collect corresponding measurements and participant-level reference data. The present study
        predicts labels assigned to public recordings. A clinical decision requires different evidence.

        [Held-out predictions](artifacts/gavd5/models/predictions.csv) ·
        [GAVD annotation source](https://github.com/Rahmyyy/GAVD) ·
        [F1 definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html)"""),
    ]


def lessons():
    names = ['00_overview_and_video_gallery','01_pose_extraction_from_raw_video',
             '02_anatomical_mask_and_tokenization','03_sjepa_model_and_pretrain_normal',
             '04_progressive_finetune_ms_pd_vicreg','05_representation_visualization','06_capstone_rf_vs_sjepa']
    builders = [inventory_lesson,pose_lesson,token_lesson,training_lesson,adaptation_lesson,
                representation_lesson,capstone_lesson]
    for name, builder in zip(names,builders,strict=True):
        yield name+'.ipynb', builder()
