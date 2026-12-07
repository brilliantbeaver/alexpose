"""Regression checks for the eight-token detector contract and paired estimand."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from aaai_gait.data import JOINTS
from aaai_gait.draft04_detector_windows import RawWindow, SCENARIOS, footprint
from aaai_gait.draft04_detector import (endpoint_metrics, fit_distance, recording_scores, repair_batch,
                                        score_available, score_challenge)


def source_window():
    t = np.arange(64) / 29.97
    xy = np.random.default_rng(121).uniform([20, 40], [140, 180], size=(64, 16, 2))
    confidence = np.ones((len(t),16))
    confidence[29:35,JOINTS.index(28)] = .49
    return RawWindow(xy, confidence, np.ones(len(t), bool), np.arange(1, len(t)+1), t, 0., 320, 240)


class BasisProbe:
    def predict(self, values):
        return values[:, :8]


MODEL = SimpleNamespace(base=BasisProbe(), own=BasisProbe(), both=BasisProbe(), both_multiplier=.5, own_multiplier=1.)


@pytest.mark.parametrize("side,start", SCENARIOS)
def test_raw_hidden_values_cannot_change_scores_or_repairs(side, start):
    w = source_window()
    changed = w.xy.copy()
    conf = w.confidence.copy()
    hidden = footprint(side, start)
    sample = w.times * 15
    use = np.ix_((sample >= start) & (sample < start + 8), hidden.any(0))
    changed[use] = [-12345, 1e6]
    conf[use] = np.nan
    other = replace(w, xy=changed, confidence=conf)
    assert hidden.sum() == 32 and hidden.reshape(8,4,16).all(axis=1).sum() == 8
    assert not hidden[:, [JOINTS.index(j) for j in (11,12,23,24)]].any()
    a, b = w.coordinates(side, start), other.coordinates(side,start)
    np.testing.assert_equal(a,b)
    assert np.isnan(a[hidden]).all()
    assert not np.allclose(w.coordinates(),other.coordinates(),equal_nan=True)
    first = repair_batch(a[None], hidden, {"A":MODEL, "X":MODEL})
    second = repair_batch(b[None], hidden, {"A":MODEL, "X":MODEL})
    for method, repaired in first.items():
        np.testing.assert_equal(repaired, second[method])
        np.testing.assert_equal(repaired[:, ~hidden], a[None, ~hidden])
    if start in (0, 24):
        assert np.isnan(first["interpolation"][:, hidden]).all()


def test_missing_anchors_unavailable_and_original_clock_unchanged():
    w = source_window()
    xy = w.xy.copy()
    xy[:, JOINTS.index(23)] = [-1, 16]
    broken = replace(w,xy=xy)
    assert np.isnan(broken.coordinates()).all()
    a = w.coordinates("right",8)
    variants = repair_batch(a[None], footprint("right", 8), {})
    assert np.isfinite(variants["interpolation"][:, footprint("right",8)]).any()


def test_source_levels_and_uncertainty():
    rows = []
    for fold in range(4):
        for j in range(4):
            s = f"{fold}-{j}"
            for method in ["visible", "both_A", "clean"]:
                for side, start in SCENARIOS:
                    rank = j if method != "visible" else -j
                    rows.append(dict(source_id=s,method=method,side=side,start=start,score=rank,
                                     available_score=rank,observable_support=True,
                                     imputed_descriptors=0,filled_fraction=.25))
    scenarios = pd.DataFrame(rows)
    roles = pd.DataFrame([dict(source_id=f"{f}-{j}",cluster_id=f"{f}-{j}",outer_fold=f,
                               binary_label=int(j>=2),categories="stroke" if j>=2 else "normal")
                          for f in range(4) for j in range(4)])
    records = recording_scores(scenarios, roles)
    metrics,effects = endpoint_metrics(records,"focal",repeats=50)
    assert metrics["normals"] == metrics["abnormal"] == 8
    assert metrics["metrics"]["both_A"]["auroc"] == 1
    visible = next(row for row in effects if row["comparator"]=="visible")
    assert visible["difference"] == visible["lower"] == visible["upper"] == 1
    scenarios.loc[0,"observable_support"] = False
    records = recording_scores(scenarios,roles)
    assert endpoint_metrics(records,"focal",repeats=50)[0]["admitted"] == 15


def test_available_distance_matches_full_and_frozen_imputer_handles_all_missing():
    w = source_window()
    windows = [w, replace(w, xy=w.xy*1.1+5)]
    data = np.stack([ww.coordinates() for ww in windows])
    meta = pd.DataFrame({"source_id":["a","b"], "sequence_id":["1","2"]})
    d = fit_distance(data,meta,["a","b"])
    table = pd.DataFrame([d.medians, np.full(16,np.nan)],columns=d.names)
    assert d.score(table).notna().all()
    available = score_available(d,table)
    np.testing.assert_allclose(available[0], d.score(table).iloc[0], atol=1e-9)
    assert np.isnan(available[1])
    scenarios, change = score_challenge(windows,meta,d,{"A":MODEL,"X":MODEL})
    assert len(scenarios) == 2*6*8 and len(change) == len(scenarios)*5


def test_distinct_recordings_in_related_series_count_separately():
    rows = []
    for fold in range(4):
        for label in [0, 1]:
            for j in range(3):
                for method in ["visible", "both_A"]:
                    rows.append(dict(recording_id=f"{fold}-{label}-{j}", cluster_id=f"{fold}-{label}-{j//2}",
                                     outer_fold=fold, binary_label=label, categories="stroke" if label else "normal",
                                     method=method, score=j if method=="visible" else j+label, support=True))
    table = pd.DataFrame(rows)
    result, effects = endpoint_metrics(table,"focal",repeats=300)
    assert result["normals"] == result["abnormal"] == 12
    assert result["folds"][0]["pairs"] == 9
    effect = next(x for x in effects if x["comparator"]=="visible")
    assert 0 < effect["difference"] < 1
    assert effect["lower"] < effect["upper"]
