"""Fit the fixed five-label GAVD comparison, or verify its saved out-of-fold run."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
from sjepa.augment import random_view
from sjepa.config import SJEPAConfig
from sjepa.losses import CenteringSharpeningCE, VICRegLoss
from sjepa.masking_v2 import sample_mask_batch
from sjepa.models import SJEPA

BASE = EXP / "artifacts/gavd5"
OUT = BASE / "models"
LABELS = ["normal", "parkinsons", "stroke", "cerebral palsy", "myopathic"]
STAGES = ["untrained", "normal_pretrained", "adapted"]
METHODS = ["majority", "visibility_rf", "rf", *STAGES]
SEED = 20261206
N_BOOT = 2000
CFG = SJEPAConfig(profile="gavd5-relative-time-v1", window_frames=16, frame_group=4,
                  encoder_dim=32, predictor_dim=32, encoder_heads=2, encoder_depth=1,
                  predictor_depth=1, batch_size=16, pretrain_epochs=4, finetune_epochs=6,
                  lr=0.001, ema_start=0.95, ema_end=0.95, vicreg_weight=0.1,
                  seed=SEED)
# Triplets in the BlazePose-33 convention. The middle index is the vertex.
ANGLES = {
    "shoulder": [(13, 11, 23), (14, 12, 24)],
    "elbow": [(11, 13, 15), (12, 14, 16)],
    "hip": [(11, 23, 25), (12, 24, 26)],
    "knee": [(23, 25, 27), (24, 26, 28)],
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_hashes():
    paths = [Path(__file__), *[EXP / "sjepa" / f"{name}.py" for name in
                              ("augment", "config", "losses", "masking_v2", "models", "tokenizer")]]
    return {str(path.relative_to(EXP)): sha(path) for path in paths}


def eligible_rows():
    cohort = pd.read_csv(BASE / "cohort.csv", keep_default_na=False)
    index = pd.read_csv(BASE / "poses_index.csv", keep_default_na=False)
    keys = ["seq", "source_id", "label", "fold"]
    joined = cohort.merge(index[keys + ["pose_eligible"]], on=keys, how="outer", indicator=True,
                          validate="one_to_one")
    if not joined._merge.eq("both").all() or (joined.pose_eligible & ~joined.eligible).any():
        raise ValueError("The sequence identity, media eligibility or fold differs between inventories.")
    rows = joined.loc[joined.pose_eligible, keys].copy()
    rows["fold"] = rows.fold.astype(int)
    rows = rows.sort_values("seq").reset_index(drop=True)
    if rows.seq.duplicated().any() or rows.groupby("source_id").fold.nunique().max() != 1:
        raise ValueError("A sequence or a source crossed partitions.")
    if rows.groupby("source_id").label.nunique().max() != 1:
        raise ValueError("The stratified source bootstrap assumes one label per source.")
    if set(rows.fold) != set(range(1, 6)) or set(rows.label) != set(LABELS):
        raise ValueError("Expected five folds and five target classes.")
    return rows


def angle_summary(xy, valid):
    """Compute projected joint angles in native-image geometry at selected times."""
    result = {}
    for joint, pairs in ANGLES.items():
        series = []
        for side, (left, vertex, right) in zip(("left", "right"), pairs, strict=True):
            a = xy[:, left] - xy[:, vertex]
            b = xy[:, right] - xy[:, vertex]
            norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            ok = valid[:, [left, vertex, right]].all(axis=1) & (norm > 1e-6)
            theta = np.full(len(xy), np.nan)
            cos = (a[ok] * b[ok]).sum(axis=1) / norm[ok]
            theta[ok] = np.rad2deg(np.arccos(np.clip(cos, -1, 1)))
            selected = theta[ok]
            stats = [np.nan] * 4
            if len(selected):
                stats = [selected.mean(), selected.std(), *np.quantile(selected, [0.1, 0.9])]
            for name, value in zip(("mean", "std", "q10", "q90"), stats, strict=True):
                result[f"{side}_{joint}_{name}"] = value
            series.append(theta)
        diff = abs(series[0] - series[1])
        result[f"{joint}_mean_absolute_asymmetry"] = np.nanmean(diff) if np.isfinite(diff).any() else np.nan
    return result


def sample_positions(time):
    """Nearest saved observation at 16 evenly spaced elapsed times; earlier wins ties."""
    time = np.asarray(time, dtype=float)
    if not len(time) or not np.isfinite(time).all() or not (np.diff(time) > 0).all():
        raise ValueError("Expected increasing, finite elapsed times.")
    grid = np.linspace(time[0], time[-1], CFG.window_frames)
    return abs(time[:, None] - grid).argmin(axis=0)


def read_sequence(path):
    """Build model inputs and report how much temporal evidence the grid retained."""
    with np.load(path, allow_pickle=False) as pose:
        idx = sample_positions(pose["timestamp_seconds"])
        usable = pose["usable"][idx].astype(bool)
        coverage = dict(n_unique_positions=len(np.unique(idx)), n_usable_positions=int(usable.sum()),
                        n_unique_usable=len(np.unique(idx[usable])))
        valid = pose["valid"][idx].astype(bool)
        confidence = np.where(valid, pose["confidence"][idx], 0)
        coords = np.where(valid[..., None], pose["relative_xy"][idx], 0)
        seq = np.concatenate([coords, confidence[..., None]], axis=-1).astype("float32")
        if seq.shape != (16, 33, 3) or not np.isfinite(seq).all():
            raise ValueError(f"Invalid input in {path}")
        angles = angle_summary(pose["xy"][idx], valid)
    return seq, angles, coverage


def balanced_weights(rows):
    """Each class has equal weight, then each of its video sources has equal weight."""
    count = rows.groupby(["label", "source_id"]).seq.transform("count")
    sources = rows.groupby("label").source_id.transform("nunique")
    w = (1 / (count * sources)).to_numpy()
    return w / w.mean()


def probe(train_z, train, test_z):
    weights = balanced_weights(train)
    scale = StandardScaler().fit(train_z, sample_weight=weights)
    model = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED)
    model.fit(scale.transform(train_z), train.label, sample_weight=weights)
    return model.predict(scale.transform(test_z))


def forest(feats, train, test, seed):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    x_tr = imputer.fit_transform(feats[train.index])
    rf = RandomForestClassifier(n_estimators=200, max_depth=8, max_features="sqrt",
                                random_state=seed, n_jobs=2)
    rf.fit(x_tr, train.label, sample_weight=balanced_weights(train))
    return rf.predict(imputer.transform(feats[test.index]))


def augmented(x):
    # A joint missing from the estimator stays missing after the geometric transform.
    view = random_view(x, flip_prob=0.0)
    view[..., :2] *= (x[..., 2:] > 0)
    return view


@torch.no_grad()
def embed(net, x):
    net.eval()
    return torch.cat([net.embed(part) for part in x.split(CFG.batch_size)]).numpy()


def train_stage(net, x, rows, fold, stage, history, example):
    adapt = stage == "adapted"
    seed = SEED + fold * 10 + int(adapt)
    torch.manual_seed(seed)
    order_rng = np.random.default_rng(seed)
    mask_rng = np.random.default_rng(seed + 100)
    optimizer = torch.optim.AdamW(net.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay)
    masked_ce = CenteringSharpeningCE(CFG.encoder_dim, CFG.center_beta, CFG.tau_pred, CFG.tau_target)
    vicreg = VICRegLoss(CFG.vicreg_sim, CFG.vicreg_var, CFG.vicreg_cov)
    epochs = CFG.finetune_epochs if adapt else CFG.pretrain_epochs
    net.train()
    for epoch in range(1, epochs + 1):
        # One visit per sequence, independent of how many frames its source supplied.
        batches = np.array_split(order_rng.permutation(rows.index), int(np.ceil(len(rows) / CFG.batch_size)))
        stats = np.zeros(3)
        for idx in batches:
            batch = x[idx]
            a = augmented(batch)
            mask = torch.from_numpy(sample_mask_batch(len(idx), 33, CFG.num_time_tokens, mask_rng))
            if fold == 1 and not example:
                for t, block in enumerate(mask[0].view(4, 33).tolist()):
                    for j, hidden in enumerate(block):
                        example.append(dict(seq=rows.loc[idx[0], "seq"], time_block=t, joint=j, target=hidden))
            pred, target = net.forward_repaired(a, batch, ~mask)
            ce = masked_ce.masked_batch(pred, target, mask)
            reg = torch.zeros(())
            if adapt:
                b = augmented(batch)
                reg = vicreg(net.view_encoder(a).mean(dim=1), net.view_encoder(b).mean(dim=1))
            loss = ce + CFG.vicreg_weight * reg
            if not torch.isfinite(loss):
                raise FloatingPointError("A training loss became nonfinite.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            net.update_target(CFG.ema_start)
            stats += len(idx) * np.array([loss.item(), ce.item(), reg.item()])
        total, ce_val, reg_val = stats / len(rows)
        history.append(dict(fold=fold, stage=stage, epoch=epoch, loss=total, masked_ce=ce_val,
                            vicreg=reg_val, n_train=len(rows), n_sources=rows.source_id.nunique(),
                            steps=len(batches)))


def embedding_diagnostics(z):
    # Use the training partition only, including all its labels at each stage.
    centered = z.astype("float64") - z.mean(axis=0, dtype="float64")
    singular = np.linalg.svd(centered, compute_uv=False)
    p = singular[singular > 1e-12] / max(singular.sum(), 1e-12)
    return dict(embedding_std=float(z.std(axis=0).mean()),
                effective_rank=float(np.exp(-(p * np.log(p)).sum())) if len(p) else 0.0)


def fit_fold(rows, x, angles, fold, tables, destination):
    train, test = rows.loc[rows.fold.ne(fold)], rows.loc[rows.fold.eq(fold)]
    if set(train.label) != set(LABELS):
        raise ValueError(f"Fold {fold} cannot train all classes")
    seed = SEED + fold
    torch.manual_seed(seed)
    net = SJEPA(CFG, repaired=True).cpu()
    pred = dict(majority=np.repeat(train.label.value_counts().idxmax(), len(test)),
                rf=forest(angles, train, test, seed),
                visibility_rf=forest(x[:, :, :, 2].mean(dim=1).numpy(), train, test, seed))
    for stage in STAGES:
        if stage != "untrained":
            subset = train[train.label.eq("normal")] if stage == "normal_pretrained" else train
            train_stage(net, x, subset, fold, stage, tables["history"], tables["mask"])
            torch.save(dict(model=net.state_dict(), teacher=net.target_encoder.state_dict()),
                       destination / f"fold{fold}_{stage}.pt")
        z_train, z_test = embed(net, x[train.index]), embed(net, x[test.index])
        pred[stage] = probe(z_train, train, z_test)
        tables["diagnostics"].append(dict(fold=fold, stage=stage, **embedding_diagnostics(z_train)))
        if fold == 1 and stage == "adapted":
            pca = PCA(n_components=2, svd_solver="full").fit(z_train)
            for split, data, z in [("train", train, z_train), ("test", test, z_test)]:
                coords = pca.transform(z)
                proj = data.copy()
                proj["fold"] = fold
                proj["split"] = split
                proj["pc1"], proj["pc2"] = coords.T
                proj["explained_1"], proj["explained_2"] = pca.explained_variance_ratio_
                tables["projection"].extend(proj.to_dict("records"))
    for model, preds in pred.items():
        tables["predictions"].extend(test.assign(model=model, predicted=preds).to_dict("records"))


def score(rows):
    hits = rows.assign(hit=rows.label.eq(rows.predicted))
    by_label = hits.groupby("label").hit.mean()
    by_source = hits.groupby(["label", "source_id"]).hit.mean().groupby("label").mean()
    # A fold score for a class absent from the test fold is undefined.
    has_five = set(by_label.index) == set(LABELS)
    return dict(n_sequences=len(rows), n_sources=rows.source_id.nunique(),
                n_labels=len(by_label), accuracy=hits.hit.mean(),
                macro_f1=f1_score(rows.label, rows.predicted, labels=LABELS, average="macro",
                                  zero_division=0) if has_five else np.nan,
                sequence_macro_recall=by_label.mean() if has_five else np.nan,
                source_macro_recall=by_source.mean() if has_five else np.nan)


def bootstrap(predictions):
    source = (predictions.assign(hit=predictions.label.eq(predictions.predicted))
              .groupby(["label", "source_id", "model"]).hit.mean().unstack())
    rng = np.random.default_rng(SEED)
    draws, observed = np.zeros((N_BOOT, 2)), np.zeros(2)
    for label in LABELS:
        rates = source.loc[label, ["rf", "adapted"]].sort_index().to_numpy()
        sampled = rng.integers(len(rates), size=(N_BOOT, len(rates)))
        draws += rates[sampled].mean(axis=1) / len(LABELS)
        observed += rates.mean(axis=0) / len(LABELS)
    series = [*draws.T, draws[:, 1] - draws[:, 0]]
    points = [*observed, observed[1] - observed[0]]
    for comparison, value, samples in zip(["rf", "adapted", "adapted_minus_rf"], points, series, strict=True):
        lower, upper = np.percentile(samples, [2.5, 97.5])
        yield dict(comparison=comparison, estimate=value, lower=lower, upper=upper, replicates=N_BOOT)


def summarize(tables):
    pred = pd.DataFrame(tables["predictions"])
    tables["metrics"] = [dict(model=m, **score(g)) for m, g in pred.groupby("model")]
    tables["fold_metrics"] = [dict(fold=f, model=m, **score(g)) for (f, m), g in pred.groupby(["fold", "model"])]
    tables["intervals"] = list(bootstrap(pred))
    for m, g in pred.groupby("model"):
        counts = pd.crosstab(g.label, g.predicted).reindex(index=LABELS, columns=LABELS, fill_value=0)
        for label, row in counts.iterrows():
            for name, count in row.items():
                tables["confusion"].append(dict(model=m, label=label, predicted=name, count=count))
        for label, h in g.groupby("label"):
            hit = h.label.eq(h.predicted)
            tables["per_class"].append(dict(model=m, label=label, n_sequences=len(h),
                                            n_sources=h.source_id.nunique(), sequence_recall=hit.mean(),
                                            source_recall=hit.groupby(h.source_id).mean().mean()))


def verify(check_inputs=True):
    report = json.loads((OUT / "run.json").read_text())
    if report["code_sha256"] != code_hashes():
        raise ValueError("Model code differs from the recorded run.")
    for filename, expected in report["result_sha256"].items():
        if sha(OUT / filename) != expected:
            raise ValueError(f"Changed model result: {filename}")
    rows = eligible_rows()
    predictions = pd.read_csv(OUT / "predictions.csv")
    if set(predictions.model) != set(METHODS):
        raise ValueError("Missing prediction methods.")
    for _, subset in predictions.groupby("model"):
        joined = rows.merge(subset, on=list(rows.columns), validate="one_to_one", how="outer", indicator=True)
        if not joined._merge.eq("both").all() or not set(joined.predicted) <= set(LABELS):
            raise ValueError("Incomplete or inconsistent held-out predictions.")
    if check_inputs:
        for filename, digest in report["input_sha256"].items():
            if sha(BASE / filename) != digest:
                raise ValueError(f"Changed model input: {filename}")
    return report


def run(destination):
    rows = eligible_rows()
    OUT.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    arrays, angles, coverage = [], [], []
    identities = {name: sha(BASE / name) for name in ("cohort.csv", "poses_index.csv")}
    recorded = pd.read_csv(BASE / "poses_index.csv", keep_default_na=False).set_index("seq")
    cohort = pd.read_csv(BASE / "cohort.csv", keep_default_na=False).set_index("seq")
    for row in rows.itertuples():
        rel = f"poses/{row.seq}.npz"
        path = BASE / rel
        identities[rel] = sha(path)
        if recorded.loc[row.seq, "pose_sha256"] != identities[rel]:
            raise ValueError(f"Sequence pose bytes differ from the extraction index: {row.seq}")
        with np.load(path, allow_pickle=False) as pose:
            bindings = dict(seq=row.seq, source_id=row.source_id, label=row.label,
                            csv_sha256=cohort.loc[row.seq, "csv_sha256"],
                            video_sha256=cohort.loc[row.seq, "video_sha256"])
            if any(str(pose[key]) != value for key, value in bindings.items()):
                raise ValueError(f"Pose provenance does not match annotation or video: {row.seq}")
        tensor, features, sampled = read_sequence(path)
        arrays.append(tensor)
        angles.append(features)
        coverage.append(sampled)
    x = torch.from_numpy(np.stack(arrays))
    features = pd.DataFrame(angles)
    tables = {name: [] for name in ["history", "predictions", "projection", "diagnostics",
                                     "mask", "per_class", "confusion"]}
    tables["features"] = pd.concat([rows, features], axis=1)
    tables["sampling"] = pd.concat([rows, pd.DataFrame(coverage)], axis=1)
    timings = []
    for fold in range(1, 6):
        tick = perf_counter()
        fit_fold(rows, x, features.to_numpy(), fold, tables, destination)
        timings.append(perf_counter() - tick)
        print(f"Completed fold {fold} in {timings[-1]:.1f} seconds", flush=True)
    summarize(tables)
    digests = {}
    for name, data in tables.items():
        filename = f"{name}.csv"
        pd.DataFrame(data).to_csv(destination / filename, index=False)
        digests[filename] = sha(destination / filename)
    report = dict(study="gavd5-relative-time-v1", code_sha256=code_hashes(), input_sha256=identities,
                  result_sha256=digests, checkpoints_sha256={p.name: sha(p) for p in sorted(destination.glob("*.pt"))},
                  versions=dict(python=platform.python_version(), numpy=np.__version__,
                                sklearn=sklearn.__version__, torch=torch.__version__, pandas=pd.__version__),
                  seed=SEED, encoder_dim=32, encoder_depth=1, predictor_dim=32, predictor_depth=1,
                  frame_group=4, sequence_positions=16, epochs=[4, 6], batch_ceiling=16, ema=.95,
                  vicreg_weight=.1, learning_rate=.001, weight_decay=.05, rf_trees=200, rf_max_depth=8,
                  probe_C=1, folds=5, bootstrap_draws=N_BOOT, device="cpu", torch_threads=2,
                  fit_seconds_by_fold=timings, elapsed_seconds=perf_counter()-start)
    (destination / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    for path in sorted(destination.iterdir(), key=lambda f: f.name == "run.json"):
        path.replace(OUT / path.name)
    verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Check the published inputs, code, CSVs and OOF coverage.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        if args.verify:
            verify()
            print("Verified model inputs, implementation, results and held-out sequence coverage.")
        else:
            OUT.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=OUT, prefix=".training-") as scratch:
                run(Path(scratch))
