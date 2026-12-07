import numpy as np

from scripts.draft04_direction_residual import project_slopes


def test_exactly_redundant_slopes_vanish_and_test_values_do_not_change_training_fit():
    rng = np.random.default_rng(18)
    x = rng.normal(size=(20, 3))
    coefficients = rng.normal(size=(3, 2))
    signed = x @ coefficients + .7
    train = np.arange(14)
    weights = rng.uniform(.5, 2, len(train))
    exp, rank, moment = project_slopes(x, signed, train, weights)
    np.testing.assert_allclose(exp, signed, atol=1e-10)
    assert rank == 4 and moment < 1e-10
    signed[14:] += 1e5
    after, _, _ = project_slopes(x, signed, train, weights)
    np.testing.assert_allclose(after, exp)
