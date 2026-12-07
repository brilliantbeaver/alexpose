import numpy as np
import pytest

from aaai_gait.draft04_masks import (
    _extended_plan, donor_indices, displacement_ranks, evaluation_banks, exchange_distal,
    joint_gap_masks, mask_audit, motion_masks,
)
from aaai_gait.masking import core_masks
from aaai_gait.model import JOINT_INDICES
from aaai_gait.retained_prediction import build_features, make_training_plan, patches


def test_exchange_applies_to_inputs_and_scored_cores_only():
    audit = mask_audit(128)
    assert audit["analytic_probability"] == .5
    assert audit["changed_cores"] == 8
    assert audit["equal_time_and_joint_type_counts"] and audit["fixed_budget"]
    bank = evaluation_banks()
    for field in ("targets", "hidden"):
        original, changed = (getattr(bank[k], field) for k in ("grouped", "exchanged"))
        np.testing.assert_equal(exchange_distal(changed), original)
        grid = changed[0].reshape(8, 16)
        if field == "targets":
            assert {JOINT_INDICES[i] for i in np.flatnonzero(grid[0])} == {25, 28, 29, 32}
    assert np.all(core_masks("A").sum(0) == 1)
    assert np.all(joint_gap_masks().sum(1) == 2)


def test_hidden_answer_and_observed_features_are_separate():
    x = np.random.default_rng(2).normal(size=(1, 32, 16, 2))
    p = patches(x)
    bank = evaluation_banks()["grouped"]
    h = bank.hidden[:1]
    t = np.flatnonzero(bank.targets[0])[:1]
    before = build_features(p, h, t)
    changed = p.copy()
    changed[h] = np.nan
    after = build_features(changed, h, t)
    for branch in ("own", "both"):
        np.testing.assert_equal(before.residual(branch), after.residual(branch))
    assert np.isfinite(before.target).all() and np.isnan(after.target).all()


def test_motion_ties_missingness_budget_and_donors():
    x = np.zeros((4, 32, 16, 2))
    x[:, :4, 0] = np.nan
    x[:, :4, 1, 0] = np.arange(4)
    ranks = displacement_ranks(x)
    assert ranks[0, 0] == .5 and ranks[0, 1] == 1
    assert len(set(ranks[0, 2:])) == 1
    masks = motion_masks(x, 10)
    np.testing.assert_array_equal(masks.sum(1), 64)
    ids = np.array(["a", "b", "a", "c"])
    donor = donor_indices(ids)
    assert set(donor) == set(range(4)) and np.all(ids != ids[donor])
    with pytest.raises(ValueError):
        donor_indices(["a", "a", "b"])


def test_candidate_schedules_weights_and_coordinates_match():
    x = np.random.default_rng(0).normal(size=(4, 32, 16, 2))
    x[:, :4, 10] = np.nan
    ids = np.array(["a", "a", "b", "c"])
    labels = ["normal"] * 4
    historical = make_training_plan(x, source_ids=ids, labels=labels, policy="A", draws=48, seed=1)
    plans = {policy: _extended_plan(x, ids, labels, policy, 48, 1) for policy in ("X", "M", "R")}
    np.testing.assert_equal(plans["X"].hidden, exchange_distal(historical.hidden))
    donors = donor_indices(ids[historical.presentation_windows])
    np.testing.assert_equal(plans["R"].hidden, plans["M"].hidden[donors])
    for plan in plans.values():
        np.testing.assert_equal(historical.p, plan.p)
        np.testing.assert_equal(historical.presentation_windows, plan.presentation_windows)
        for sid in set(ids):
            use = ids[plan.presentation_windows[plan.row_presentations]] == sid
            assert np.isclose(plan.weights[use].sum(), len(plan.weights) / len(set(ids)))
        assert np.isfinite(plan.p[plan.presentation_windows[plan.row_presentations], plan.target_indices]).all()


def test_shared_bank_resampling_preserves_additive_interaction():
    import pandas as pd
    from scripts.draft04_masks_fit import paired_bank_effects

    # X minus A varies by recording. Identical variation in all banks cancels
    # in every shared bootstrap draw, including linked recordings in one fold.
    rows = []
    for fold in range(4):
        for i, cluster in enumerate(("a", "a", "b")):
            for bank, offset in (("grouped", 2), ("exchanged", 1), ("scattered", 0)):
                for policy, loss in (("X", 20 + i + offset), ("A", 10)):
                    rows.append(dict(outer_fold=fold, cluster_id=f"{fold}-{cluster}",
                                     source_id=f"{fold}-{i}", policy=policy, bank=bank, loss_both=loss))
    summary, paired = paired_bank_effects(pd.DataFrame(rows), draws=100)
    assert len(paired) == 12
    r = summary.set_index("contrast").loc["grouped_minus_exchanged"]
    np.testing.assert_allclose([r.mse_difference, r.ci_low, r.ci_high], 1)
