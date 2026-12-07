"""The sign intervention must preserve motion magnitude and measurement support."""
import numpy as np
import pandas as pd
import pytest

from worldmodels.draft04_direction import TARGET_JOINTS, feature_sets, group_scores, motion_state


def test_causal_slope_and_stale_anchor():
    t = (np.arange(16) * .1)[None]
    v = np.ones((1, 16, 16), bool)
    x = np.broadcast_to(np.stack((2*t, -3*t), axis=-1)[:, :, None], (1, 16, 16, 2)).copy()
    v[0, 15, TARGET_JOINTS[0]] = False
    v[0, :, TARGET_JOINTS[1]] = False
    v[0, 12:, TARGET_JOINTS[2]] = False
    x[~v] = np.nan
    posture, slope, anchor, known = motion_state(x, v, t)
    np.testing.assert_allclose(anchor[0, 0], [2.8, -4.2])
    np.testing.assert_allclose(slope[0, :6], [2, -3, 0, 0, 2, -3])
    np.testing.assert_allclose(posture[0, 24:27], [.1, 0, .4], atol=1e-8)
    assert not known[0, 1]
    features = feature_sets(posture, slope)
    np.testing.assert_array_equal(features["directional"][:, :-16], features["unsigned"])
    np.testing.assert_array_equal(features["reversed"][:, :-16], features["unsigned"])
    np.testing.assert_array_equal(features["reversed"][:, -16:], -slope)
    with pytest.raises(ValueError):
        motion_state(np.repeat(x, 2, axis=1), np.repeat(v, 2, axis=1), np.repeat(t, 2, axis=1))


def test_sequence_without_many_windows_gets_equal_weight():
    rows = pd.DataFrame({
        "label": ["normal"] * 3, "group_id": ["a"] * 3, "fold": [1] * 3,
        "horizon": [8] * 3, "model": ["directional"] * 3,
        "sequence_id": ["one", "one", "two"], "error": [1., 3., 8.],
    })
    assert group_scores(rows).error.item() == 5.
