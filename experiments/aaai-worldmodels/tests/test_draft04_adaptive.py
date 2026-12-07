import numpy as np

from worldmodels.draft04_adaptive import coefficients, mixing_weight, state


def test_scalar_is_the_clipped_optimum_and_falls_back_without_bilateral_support():
    delta = np.ones((5,8,8,2))
    values = np.array([-.4,.3,1.5,.75,.3])[:,None,None,None] * delta
    mask = np.ones((5,8,8),bool)
    mask[3,:,4:] = False
    delta[4] = 0
    weight, fallback = mixing_weight(delta, values, mask)
    np.testing.assert_allclose(weight, [0,.3,1,.5,.5])
    np.testing.assert_array_equal(fallback, [False,False,False,True,True])


def test_quadratic_scoring_matches_direct_error_with_missing_coordinates():
    rng = np.random.default_rng(1)
    delta, target = rng.normal(size=(2,3,8,8,2))
    mask = rng.random((3,8,8)) > .25
    w = np.array([0.,.47,1.])
    a, b, c = coefficients(delta, target, mask)
    sq = ((target - w[:,None,None,None]*delta)**2).mean(axis=-1)
    losses = [np.sum(sq[:,:,s] * mask[:,:,s],axis=(1,2))/mask[:,:,s].sum(axis=(1,2))
              for s in (slice(0,4), slice(4,8))]
    np.testing.assert_allclose(c-2*w*a+w*w*b, np.mean(losses,axis=0))


def test_earlier_anchor_never_sees_next_block():
    block = np.zeros((1,8,8,2))
    block[0,5:,0,:] = np.nan
    mask = np.isfinite(block).all(axis=-1)
    block[0,4,0,:] = 1
    _, anchor, known = state(block, mask)
    np.testing.assert_array_equal(anchor[0,0], [1,1])
    assert known.all()
