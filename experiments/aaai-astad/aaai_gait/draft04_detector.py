"""One-window repairs and recording-level analyses for simulated leg gaps."""
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .data import JOINTS
from .draft04_detector_windows import FPS, SCENARIOS, SIDES, footprint
from .iteration_scoring import FOCAL, NormalDistance, aggregate_descriptors, local_movement_features
from .retained_prediction import build_features, patches


def interpolate_visible(visible, hidden):
    """Only requested entries bounded by observations of the same joint can change."""
    result = visible.copy()
    for j in np.flatnonzero(hidden.any(axis=0)):
        finite = np.flatnonzero(np.isfinite(visible[:, j]).all(1))
        if len(finite) < 2:
            continue
        q = np.flatnonzero(hidden[:, j])
        q = q[(q > finite[0]) & (q < finite[-1])]
        for axis in range(2):
            result[q, j, axis] = np.interp(q, finite, visible[finite, j, axis])
    return result


def repair_batch(visible, hidden, bundles):
    """Retained model draws use only original visible positions in the same window."""
    result = {"visible": visible, "interpolation": np.stack([interpolate_visible(v, hidden) for v in visible])}
    if np.isfinite(visible[:, hidden]).any():
        raise ValueError("Hidden samples must already be missing before repair")
    anchor = np.isfinite(visible[:, :, JOINTS.index(23), 0])[:, :, None, None]
    result["interpolation"] = np.where(anchor, result["interpolation"], np.nan)
    if not bundles:
        return result
    readouts = {"own_A": ("A", "own"), "both_A": ("A", "both"), "both_X": ("X", "both")}
    result.update({name: visible.copy() for name in readouts})
    token_mask = hidden.reshape(8, 4, 16).all(axis=1).ravel()
    queries = np.flatnonzero(token_mask)
    p = patches(visible)
    w = np.repeat(np.arange(len(visible)), len(queries))
    q = np.tile(queries, len(visible))
    for begin in range(0, len(w), 512):
        wi, qi = w[begin:begin+512], q[begin:begin+512]
        feat = build_features(p[wi], np.broadcast_to(token_mask, (len(wi), 128)), qi)
        s = feat.support
        # Shared visible-context admission. The hidden target's validity is inaccessible.
        ok = (s["own_times"] >= 2) & (s["other_times"] >= 2)
        for name, (policy, branch) in readouts.items():
            model = bundles[policy]
            pred = model.base.predict(feat.own)
            gate = getattr(model, f"{branch}_multiplier")
            if gate:
                pred = pred + gate * getattr(model, branch).predict(feat.residual(branch))
            block = (qi[ok] // 16 * 4)[:, None] + np.arange(4)
            result[name][wi[ok, None], block, (qi[ok] % 16)[:, None]] = pred[ok].reshape(-1, 4, 2)
    # A pelvis and usable scale are needed at every filled sample for any method.
    return {k: np.where(anchor, v, np.nan)
            for k, v in result.items()}


def score_available(distance, table):
    """Distance in each observed descriptor subspace using the frozen covariance."""
    a = table.loc[:, list(distance.names)].to_numpy(float)
    standardized = distance.scaler.transform(np.where(np.isfinite(a), a, distance.medians))
    z = standardized - distance.covariance.location_
    scores = np.full(len(z), np.nan)
    for row, use in enumerate(np.isfinite(a)):
        if use.any():
            cov = distance.covariance.covariance_[np.ix_(use, use)]
            scores[row] = z[row, use] @ np.linalg.pinv(cov, hermitian=True) @ z[row, use] / use.sum()
    return scores


def fit_distance(clean, metadata, fit_ids):
    mask = metadata.source_id.isin(fit_ids).to_numpy()
    values, names = local_movement_features(clean[mask], FPS)
    table = aggregate_descriptors(values, names, metadata.loc[mask])
    if not np.isfinite(table).any(axis=1).all() or set(table.index) != set(fit_ids):
        raise ValueError("A declared fitting source has no clean descriptors")
    return NormalDistance.fit(table, fit_ids)


def score_challenge(windows, metadata, distance, bundles, single_joint=False):
    """Compute distances after within-sequence and within-recording aggregation."""
    rows, changes = [], []
    for side, offset in SCENARIOS:
        joint = (27 if side == "left" else 28) if single_joint else None
        hidden = footprint(side, offset, joint)
        visible = np.stack([w.coordinates(side, offset, joint) for w in windows])
        methods = repair_batch(visible, hidden, bundles)
        clean = np.stack([w.coordinates() for w in windows])
        methods["clean"] = clean
        for method, data in methods.items():
            values, names = local_movement_features(data, FPS)
            table = aggregate_descriptors(values, names, metadata)
            if method == "visible":
                side_features = [s for s in names if s.startswith((side + "_ankle_", side + "_knee_"))]
                supported = table[side_features].notna().any(axis=1)
                original = table
            available = np.isfinite(table).sum(axis=1)
            fill = np.isfinite(data[:, hidden]).all(axis=-1).mean(axis=1)
            filled = aggregate_descriptors(fill[:, None], ["filled"], metadata).filled
            scores = pd.DataFrame(dict(score=distance.score(table), available_score=score_available(distance, table),
                                       observed_descriptors=available, observable_support=supported,
                                       imputed_descriptors=len(names)-available, filled_fraction=filled))
            scores["method"], scores["side"], scores["start"] = method, side, offset
            rows.append(scores.reset_index())
            for name in (f"{side}_ankle_x_iqr_torso", f"{side}_ankle_y_iqr_torso",
                         f"{side}_knee_iqr_deg", "left_minus_right_knee_median_deg",
                         "left_minus_right_ankle_x_iqr_torso"):
                delta = (table[name] - original[name]).rename("change_from_visible").to_frame()
                delta["descriptor"], delta["side"], delta["start"], delta["method"] = name, side, offset, method
                changes.append(delta.reset_index())
    return pd.concat(rows, ignore_index=True), pd.concat(changes, ignore_index=True)


def natural_gaps(windows, metadata):
    """Runs with the same missing distal footprint in clean windows on the 15 Hz clock."""
    records = []
    for w, source in zip(windows, metadata.source_id):
        clean = w.coordinates()
        for side, joints in SIDES.items():
            absent = ~np.isfinite(clean[:, [JOINTS.index(j) for j in joints]]).all(axis=2)
            pattern = absent @ np.array([1, 2, 4, 8])
            boundaries = np.r_[0, np.flatnonzero(np.diff(pattern)) + 1, len(pattern)]
            for i, j in zip(boundaries[:-1], boundaries[1:]):
                if pattern[i]:
                    records.append((source, side, int(j-i), int(pattern[i])))
    counts = Counter(records)
    return pd.DataFrame([(*key, n) for key, n in sorted(counts.items())],
                        columns=["source_id", "side", "samples", "missing_joint_bits", "runs"])


def recording_scores(scenarios, roles):
    """All eight scenario scores remain linked for cohort admission and uncertainty."""
    if scenarios.duplicated(["source_id", "method", "side", "start"]).any():
        raise ValueError("Duplicate scenario scores")
    grouped = scenarios.groupby(["source_id", "method"])
    if (grouped.size() != len(SCENARIOS)).any():
        raise ValueError("A recording is missing a declared scenario")
    m = grouped.agg(score=("score", "mean"), available_score=("available_score", "mean"),
                    n_available_scores=("available_score", "count"), support=("observable_support", "all"),
                    imputed_fraction=("imputed_descriptors", lambda x: x.mean() / 16),
                    filled_fraction=("filled_fraction", "mean")).reset_index()
    m.loc[m.n_available_scores != len(SCENARIOS), "available_score"] = np.nan
    if "recording_id" not in roles:
        roles = roles.assign(recording_id=roles.cluster_id)
    linked = m.merge(roles[["source_id","cluster_id","recording_id","outer_fold","binary_label","categories"]],
                     on="source_id", validate="many_to_one")
    # Confirmed duplicate uploads share one score. Cluster membership was frozen before scoring.
    g = linked.groupby(["recording_id", "cluster_id", "outer_fold", "binary_label", "categories", "method"])
    return g.agg(score=("score", "mean"), available_score=("available_score", lambda x: x.mean(skipna=False)),
                 support=("support", "all"), upload_count=("source_id", "nunique"),
                 imputed_fraction=("imputed_fraction", "mean"),
                 filled_fraction=("filled_fraction","mean")).reset_index()


def endpoint_metrics(recordings, name, score="score", repeats=2000, seed=4204):
    """Fold pair counts weight AUROC. Matched clusters stay together in all draws."""
    subset = recordings.copy()
    if name != "broad":
        members = set(FOCAL[1:]) if name == "focal" else {name}
        focal = subset.categories.map(lambda value: bool(set(value.split("|")) & members))
        subset = subset.loc[subset.binary_label.eq(0) | focal]
    support = subset.groupby("recording_id").support.all()
    ids = support[support].index
    data = subset[subset.recording_id.isin(ids)]
    groups = ["outer_fold","recording_id","cluster_id","binary_label"]
    piv = data.pivot(index=groups, columns="method", values=score).dropna().reset_index()
    methods = [k for k in piv if k not in groups]
    # Difference is paired on identical sources for every available method.
    rng = np.random.default_rng(seed)
    by_fold, conditionals, counts = [], [], []
    for fold in range(4):
        frame = piv[piv.outer_fold == fold]
        normal, abnormal = frame[frame.binary_label == 0], frame[frame.binary_label == 1]
        n, a = len(normal), len(abnormal)
        if not n or not a:
            continue
        def weights(frame):
            # Sampling a cluster replicates every recording within it. Bootstrap class
            # sizes can change when related groups contain unequal numbers of recordings.
            groups, keys = np.unique(frame.cluster_id, return_inverse=True)
            multiplicities = rng.multinomial(len(groups), np.full(len(groups),1/len(groups)), size=repeats)
            raw = multiplicities[:,keys]
            return raw / raw.sum(axis=1,keepdims=True)
        normal_weight, abnormal_weight = weights(normal), weights(abnormal)
        draws = {}
        for method in methods:
            pos, neg = abnormal[method].to_numpy()[:, None], normal[method].to_numpy()[None, :]
            pair = (pos > neg).astype(float) + .5 * (pos == neg)
            draws[method] = ((abnormal_weight @ pair) * normal_weight).sum(axis=1)
            by_fold.append(dict(fold=fold, method=method, normal=n, abnormal=a, pairs=n*a, auroc=pair.mean(),
                                average_precision=average_precision_score(frame.binary_label, frame[method]),
                                prevalence=a/(a+n)))
        conditionals.append(draws)
        counts.append(n*a)
    fold_rows = pd.DataFrame(by_fold)
    out = dict(endpoint=name, score=score, total_with_scores=int(subset.recording_id.nunique()),
               admitted=len(piv), normals=int(piv.binary_label.eq(0).sum()),
               abnormal=int(piv.binary_label.eq(1).sum()), supported_folds=len(counts))
    if len(counts) != 4:
        return out | {"status":"unavailable_four_folds", "folds":by_fold}, []
    weights = np.array(counts) / sum(counts)
    estimates = {}
    for method in methods:
        f = fold_rows[fold_rows.method.eq(method)]
        estimates[method] = dict(auroc=float(weights @ f.auroc),
                                 average_precision=float(f.average_precision.mean()))
    effects = []
    for reference in ("visible", "interpolation", "own_A", "both_X", "clean"):
        if reference not in methods or "both_A" not in methods:
            continue
        delta = sum(w*(d["both_A"]-d[reference]) for w,d in zip(weights, conditionals))
        effects.append(dict(endpoint=name, comparator=reference, metric=score,
                            difference=estimates["both_A"]["auroc"]-estimates[reference]["auroc"],
                            lower=float(np.quantile(delta,.025)), upper=float(np.quantile(delta,.975))))
    return out | dict(status="complete", prevalence=out["abnormal"]/len(piv), metrics=estimates, folds=by_fold), effects


def quality_view_table(windows, metadata, side=None, offset=None):
    """Nuisance-only measurements from camera tags and visible coordinate fractions."""
    clean = np.stack([w.coordinates(side, offset) for w in windows])
    fractions = np.isfinite(clean).all(axis=-1).mean(axis=1)
    categories = ("front", "back", "left", "right", "unknown")
    def view_types(value):
        v = str(value).lower()
        labels = [c for c in categories[:-1] if c in v]
        return labels or ["unknown"]
    view = np.asarray([[int(k in view_types(v)) for k in categories] for v in metadata.view])
    names = [f"available_{j}" for j in JOINTS] + [f"view_{k}" for k in categories]
    return aggregate_descriptors(np.c_[fractions,view], names, metadata)


def nuisance_challenge(fitting_windows, fitting_meta, tests, test_meta, fit_ids, movements):
    training = quality_view_table(fitting_windows, fitting_meta)
    distance = NormalDistance.fit(training, fit_ids)
    rows = []
    for side, offset in SCENARIOS:
        s = movements[(movements.method=="visible") & (movements.side==side) & (movements.start==offset)].copy()
        table = quality_view_table(tests, test_meta, side, offset)
        s["score"] = s.source_id.map(distance.score(table))
        s["available_score"] = s.score
        s["imputed_descriptors"] = 0
        s["method"] = "view_missingness"
        s["filled_fraction"] = 0
        rows.append(s)
    return pd.concat(rows, ignore_index=True)


def affected_recordings(recordings):
    """Changes in the focal paired AUROC contrast after leaving one cluster out."""
    records = recordings.loc[recordings.method.isin(["visible","both_A"]) & recordings.support]
    records = records[records.categories.map(lambda v: bool(set(v.split("|")) & set(FOCAL)))]
    wide = records.pivot(index=["recording_id","cluster_id","outer_fold","binary_label"],columns="method",values="score").dropna().reset_index()
    if not {"visible","both_A"}.issubset(wide):
        return pd.DataFrame()
    def difference(table):
        gain, pairs, valid = 0., 0, 0
        for fold in range(4):
            group=table[table.outer_fold==fold]
            n=int(sum(group.binary_label==0)); a=len(group)-n
            if a*n:
                valid+=1
                counts=[]
                for name in ["both_A","visible"]:
                    p=group.loc[group.binary_label==1,name].to_numpy()[:, None]
                    q=group.loc[group.binary_label==0,name].to_numpy()[None,:]
                    counts.append(np.sum(p>q) + .5*np.sum(p==q))
                gain+=counts[0]-counts[1]; pairs+=a*n
        return gain/pairs if valid==4 else np.nan
    full=difference(wide)
    return pd.DataFrame([dict(cluster_id=k,delta_full=full,delta_without=difference(wide[wide.cluster_id!=k])) for k in sorted(set(wide.cluster_id))])
