"""Refit the anatomical and exchanged training policies for one frozen fold and seed."""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from aaai_gait.data import file_sha256
from aaai_gait.draft04_detector_windows import materialize
from aaai_gait.draft04_masks import fit_outer_models

BASE = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--accepted", type=Path, required=True)
    parser.add_argument("--roles", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=BASE / "docs/draft04/evidence/prediction")
    parser.add_argument("--fold", type=int, choices=range(4), default=0)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    start = time.perf_counter()
    design = json.loads((args.run / "protocol.json").read_text())
    inputs = [("accepted_sha256", args.accepted), ("roles_sha256", args.roles)]
    for key, path in inputs:
        if file_sha256(path) != design[key]:
            raise ValueError(f"Different inputs for {key}")
    for path, expected in design["producers"].items():
        if file_sha256(BASE / path) != expected:
            raise ValueError(f"Producer changed since freezing: {path}")
    windows, meta = materialize(args.accepted)
    x = np.stack([w.coordinates() for w in windows])
    tokens = np.isfinite(x.reshape(-1, 8, 4, 16, 2)).all(axis=(2, 4))
    usable = tokens[:, :, 8:].any(axis=(1, 2))
    for start_slot in (6, 7):
        usable &= np.count_nonzero(tokens[:, :, start_slot::2].any(axis=2), axis=1) >= 2
    roles = pd.read_csv(args.roles)
    seed = design["training_seeds"][0] if args.seed is None else args.seed
    if seed not in design["training_seeds"]:
        raise ValueError("The selected seed is outside the frozen design")
    fold = args.fold
    role_key = f"role_fold_{fold}"
    fit = roles[role_key].eq("train")
    available = roles.source_id.isin(meta.loc[usable, "source_id"])
    roles = roles[(~fit | available) & roles[role_key].isin(("train", "reference", "test"))]
    reference_path = args.run / f"seed_{seed}_fold_{fold}.joblib"
    saved = joblib.load(reference_path)
    replay, _ = fit_outer_models(x[usable], meta[usable].reset_index(drop=True), roles, fold, seed=seed,
                                 draws=design["draws"], policies=("A", "X"))
    max_diff = {}
    for policy, rerun in replay.items():
        diffs = []
        expected = saved[policy]
        for a, b in [(rerun.base.ridge, expected.base.ridge), (rerun.own, expected.own), (rerun.both, expected.both)]:
            for name in ("coef", "intercept", "scale", "center"):
                first, second = getattr(a, name), getattr(b, name)
                np.testing.assert_allclose(first, second, rtol=1e-10, atol=1e-10)
                diffs.append(float(np.max(np.abs(first - second))))
        assert rerun.own_multiplier == expected.own_multiplier
        assert rerun.both_multiplier == expected.both_multiplier
        max_diff[policy] = max(diffs)
    record = dict(run_id=args.run.name, fold=fold, seed=seed, policies=list(replay),
                  checkpoint_sha256=file_sha256(reference_path), maximum_absolute_difference=max_diff,
                  parameter_check="baseline, own and both coefficients, intercept, centering, scale and multipliers",
                  provenance="fresh-process producer replay", seconds=time.perf_counter() - start)
    args.out.mkdir(parents=True, exist_ok=True)
    filename = "refit_check.json" if args.seed is None and fold == 0 else f"refit_seed_{seed}_fold_{fold}.json"
    path = args.out / filename
    path.write_text(json.dumps(record, indent=2) + "\n")
    print(record)


if __name__ == "__main__":
    main()
