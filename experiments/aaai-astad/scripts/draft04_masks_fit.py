"""Fit the new normal-only completion study and evaluate fixed banks on held-out normals."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from aaai_gait.data import file_sha256
from aaai_gait.draft04_detector_windows import materialize
from aaai_gait.draft04_masks import POLICIES, PRIMARY_BANKS, evaluation_banks, fit_outer_models
from aaai_gait.iteration_scoring import aggregate_target_profiles, compress_target_rows
from aaai_gait.retained_prediction import iter_feature_batches

BASE = Path(__file__).resolve().parents[1]
DEFAULT_ROLES = BASE / "docs/draft04/evidence/detection/catalog_roles.csv"
DEFAULT_INPUT = BASE / "docs/draft04/evidence/cohort/accepted_sequences.csv"
OUT = BASE / "docs/draft04/evidence/prediction"
PRODUCTS = BASE / "artifacts/draft04/prediction"


def score_bank(x, meta, bank, eligibility_rule, models):
    pieces = {policy: [] for policy in models}
    for rows, feat in iter_feature_batches(x, bank, rule=eligibility_rule):
        keys = rows[["window_index", "joint", "patch_index"]]
        for policy, model in models.items():
            predictions = model.predict_features(feat)
            errors = {f"loss_{branch}": np.square(values - feat.target).mean(axis=1)
                      for branch, values in predictions.items()}
            pieces[policy].append(keys.assign(**errors))
    outputs, coverage = [], []
    for policy, parts in pieces.items():
        if not parts:
            continue
        compact = compress_target_rows(pd.concat(parts, ignore_index=True))
        profiles, support = aggregate_target_profiles(compact, meta)
        if len(profiles):
            means = profiles.groupby("source_id")[["loss_base", "loss_own", "loss_both"]].mean().reset_index()
            outputs.append(means.assign(policy=policy))
        if len(support):
            coverage.append(support.assign(policy=policy))
    return (pd.concat(outputs, ignore_index=True) if outputs else pd.DataFrame(),
            pd.concat(coverage, ignore_index=True) if coverage else pd.DataFrame())


def paired_bank_effects(losses, seed=42, draws=2000):
    """Shared within-fold cluster draws for paired differences and their interaction.

    The three bank contrasts and interaction use one intersection of units. Logs
    of excluded sources let the reader see any cost of this restriction.
    """
    table = losses.pivot(index=["outer_fold", "cluster_id", "source_id"],
                         columns=["bank", "policy"], values="loss_both")
    comparisons = {bank: table[bank, "X"] - table[bank, "A"] for bank in PRIMARY_BANKS}
    d = pd.DataFrame(comparisons).dropna()
    if d.empty or set(d.index.get_level_values("outer_fold")) != {0, 1, 2, 3}:
        return pd.DataFrame(), d
    d["grouped_minus_exchanged"] = d.grouped - d.exchanged
    d["grouped_minus_scattered"] = d.grouped - d.scattered
    rng = np.random.default_rng(seed)
    boot = np.zeros((draws, len(d.columns)))
    for _, fold in d.groupby(level="outer_fold"):
        # A sampled cluster carries all its recordings and conditions together.
        totals = fold.groupby(level="cluster_id").sum()
        size = fold.groupby(level="cluster_id").size().to_numpy()
        selected = rng.integers(len(size), size=(draws, len(size)))
        boot += len(fold) / len(d) * totals.to_numpy()[selected].sum(axis=1) / size[selected].sum(axis=1)[:, None]
    intervals = np.quantile(boot, [.025, .975], axis=0)
    summary = pd.DataFrame(dict(contrast=d.columns, n_recordings=len(d), mse_difference=d.mean().to_numpy(),
                                ci_low=intervals[0], ci_high=intervals[1], n_resamples=draws,
                                bootstrap_seed=seed))
    return summary, d


def frozen_identity(accepted, roles, seeds, draws, policies, coverage):
    inputs = pd.read_csv(accepted)
    if inputs.empty:
        raise ValueError("The accepted pose table is empty")
    sources = ["aaai_gait/draft04_masks.py", "aaai_gait/draft04_detector_windows.py", "aaai_gait/data.py",
               "aaai_gait/retained_prediction.py", "aaai_gait/masking.py", "aaai_gait/model.py",
               "aaai_gait/iteration_scoring.py", "scripts/draft04_masks_fit.py"]
    design = dict(protocol="draft04-new-encoding-completion-v1", coverage=coverage, objective="normal-source coordinate MSE",
                  windows="nonoverlapping 32 samples at 15 Hz", baseline_alpha=1,
                  candidate_alphas=[.1, 1., 10.], multipliers=[0., .5, 1.], internal_folds=3,
                  policies=list(policies), training_seeds=list(seeds), draws=draws,
                  banks={k: v.metadata for k, v in evaluation_banks().items()},
                  accepted_sha256=file_sha256(accepted), roles_sha256=file_sha256(roles),
                  producers={s: file_sha256(BASE / s) for s in sources})
    identity = hashlib.sha256(json.dumps(design, sort_keys=True).encode()).hexdigest()[:20]
    return identity, design


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--accepted", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--roles", type=Path, default=DEFAULT_ROLES)
    parser.add_argument("--coverage", choices=("full", "available"), default="full")
    parser.add_argument("--seeds", default="42,1042")
    parser.add_argument("--draws", default=512, type=int)
    args = parser.parse_args()
    seeds = tuple(int(s) for s in args.seeds.split(","))
    identity, design = frozen_identity(args.accepted, args.roles, seeds, args.draws, POLICIES, args.coverage)
    folder = PRODUCTS / identity
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "protocol.json").write_text(json.dumps(design, indent=2) + "\n")
    start = time.perf_counter()
    windows, meta = materialize(args.accepted)
    if not windows:
        raise ValueError("No accepted 32-sample windows")
    x = np.stack([w.coordinates() for w in windows])
    roles = pd.read_csv(args.roles)
    # A fitting window must supply a complete four-sample answer and permitted
    # context at two patch times per side before any artificial masking.
    valid = np.isfinite(x.reshape(-1, 8, 4, 16, 2)).all(axis=(2, 4))
    fit_ok = valid[:, :, 8:].any(axis=(1, 2))
    for side in (0, 1):
        fit_ok &= valid[:, :, 6 + side::2].any(axis=2).sum(axis=1) >= 2
    normal_windows = meta.label.eq("normal").to_numpy()
    observed = set(meta.loc[fit_ok & normal_windows, "source_id"])
    observed_test = set(meta.loc[normal_windows, "source_id"])
    role_audit = []
    if roles.duplicated("source_id").any():
        raise ValueError("Duplicate source in split registry")
    for fold in range(4):
        col = f"role_fold_{fold}"
        active = roles[roles[col].isin(("train", "reference", "test"))]
        if active.groupby("cluster_id")[col].nunique().max() != 1:
            raise ValueError("A linked recording spans outer roles")
        for role in ("train", "reference", "test"):
            group = roles.loc[roles[col].eq(role) & roles.binary_label.eq(0)]
            available = observed if role == "train" else observed_test
            role_audit.append(dict(outer_fold=fold, role=role, declared=len(group),
                                   available=int(group.source_id.isin(available).sum()),
                                   missing_ids="|".join(sorted(set(group.source_id) - available))))
        if args.coverage == "available":
            roles.loc[roles[col].eq("train") & ~roles.source_id.isin(observed), col] = "unavailable"
    pd.DataFrame(role_audit).to_csv(folder / "normal_roles.csv", index=False)
    if args.coverage == "full" and any(r["declared"] != r["available"] for r in role_audit):
        raise ValueError("Declared role coverage incomplete; use the separately identified --coverage available analysis")
    print(f"Frozen {identity}: {len(observed)} usable fitting-normal recordings", flush=True)
    all_losses, all_support = [], []
    for seed in seeds:
        for fold in range(4):
            fit_roles = roles.loc[roles[f"role_fold_{fold}"].eq("train")]
            missing_fit = set(fit_roles.source_id) - set(meta.source_id)
            if missing_fit:
                raise ValueError(f"Fold {fold} lacks accepted windows from {len(missing_fit)} fitting normals")
            checkpoint = folder / f"seed_{seed}_fold_{fold}.joblib"
            if checkpoint.is_file():
                models = joblib.load(checkpoint)
            else:
                fit_registry = roles.loc[roles[f"role_fold_{fold}"].isin(("train", "reference", "test"))]
                models, candidates = fit_outer_models(x[fit_ok], meta.loc[fit_ok].reset_index(drop=True),
                                                      fit_registry, fold, seed=seed, draws=args.draws)
                candidates.to_csv(folder / f"seed_{seed}_fold_{fold}_candidates.csv.gz", index=False)
                tmp = checkpoint.with_suffix(".pending")
                joblib.dump(models, tmp)
                tmp.replace(checkpoint)
                print(f"Saved {checkpoint.name} after {time.perf_counter() - start:.1f} s", flush=True)
            heldout = roles.loc[roles[f"role_fold_{fold}"].eq("test") & roles.binary_label.eq(0)]
            test = meta.source_id.isin(heldout.source_id) & meta.label.eq("normal")
            if not test.any():
                continue
            for name, bank in evaluation_banks().items():
                loss, support = score_bank(x[test], meta.loc[test].reset_index(drop=True), bank,
                                           "historical_own" if name == "scattered" else "paired_legs", models)
                for table, sink in ((loss, all_losses), (support, all_support)):
                    if len(table):
                        table["cluster_id"] = table.source_id.map(roles.set_index("source_id").cluster_id)
                        sink.append(table.assign(bank=name, outer_fold=fold, seed=seed))
    if not all_losses:
        raise ValueError("No held-out normal source supplied the eight-joint support needed for a paired loss")
    losses = pd.concat(all_losses, ignore_index=True)
    losses.to_csv(folder / "normal_source_losses.csv", index=False)
    pd.concat(all_support, ignore_index=True).to_csv(folder / "distinct_target_coverage.csv", index=False)
    summaries = []
    for seed, group in losses.groupby("seed"):
        summary, paired = paired_bank_effects(group)
        paired.to_csv(folder / f"paired_seed_{seed}.csv")
        if len(summary):
            summaries.append(summary.assign(seed=seed))
    if summaries:
        pd.concat(summaries, ignore_index=True).to_csv(folder / "paired_effects.csv", index=False)
    design.update(command=sys.argv[1:], python=sys.version, run_id=identity, wall_seconds=time.perf_counter() - start, windows=len(x),
                  output_hashes={p.name: file_sha256(p) for p in sorted(folder.iterdir()) if p.name != "result.json"})
    (folder / "result.json").write_text(json.dumps(design, indent=2) + "\n")
    print(f"Completed {identity}. Results are in {folder}")


if __name__ == "__main__":
    main()
