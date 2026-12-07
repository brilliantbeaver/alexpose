"""Regression checks for native timing and transitive recording isolation."""
import numpy as np
import pandas as pd

from worldmodels.draft04_coverage import assign_folds, grid_spans, source_groups
from worldmodels.draft04_coverage_transport import leg_mse


def test_relation_closure_connects_series_with_shared_footage():
    uploads = pd.DataFrame(dict(source_id=['a','b','c','d','e'],recording_id=['x','x','y','z','p'],
                                current_video_sha256=['','','q','q','r']))
    series = pd.DataFrame(dict(source_id=['b','c'],series=['room','room']))
    ids = source_groups(uploads, series)
    assert len({ids[s] for s in 'abcd'}) == 1
    assert ids['e'] != ids['a']


def test_native_indices_do_not_bridge_missing_image_or_clock_gap():
    frames = np.array([4,5,6,8,9,10,11,12])
    times = np.array([7.0,7.1,7.2,7.4,7.5,7.6,8.1,8.2])
    chunks = list(grid_spans(frames,times))
    assert [frames[ix].tolist() for ix,_ in chunks] == [[4,5,6],[8,9,10],[11,12]]
    for indices,grid in chunks:
        np.testing.assert_allclose(times[indices],grid)


def test_groups_stay_together_even_when_an_upload_has_multiple_annotations():
    meta = pd.DataFrame(dict(group_id=['a','a','b','c','c','d','e','f','g'],
                             label=['stroke','myopathic','normal','normal','normal','normal','normal','normal','style']))
    assert meta.assign(fold=assign_folds(meta)).groupby('group_id').fold.nunique().eq(1).all()


def test_distal_loss_gives_each_leg_equal_weight_with_unequal_visibility():
    target = np.zeros((1,8,8,2))
    pred = target.copy()
    pred[:,:,:4] = 2
    support = np.ones((1,8,8),bool)
    support[:,:,:4] = False
    support[:,0,0] = True
    np.testing.assert_allclose(leg_mse(pred,target,support),[2.0])


def test_cross_label_intersections_are_inclusive_and_confined_to_same_upload():
    from worldmodels.draft04_coverage_overlap import overlaps
    catalog = pd.DataFrame([
        ('a','s1','g','abnormal',1,100),
        ('a','s2','g','stroke',50,80),
        ('a','s3','g','normal',51,90),
        ('b','s4','g','stroke',40,100),
    ], columns=['source_id','sequence_id','group_id','label','first_frame','last_frame'])
    window = catalog.iloc[[0]].copy().assign(window_id='w',first_frame=40,last_frame=50)
    result = overlaps(window,catalog)
    assert result.sequence_id_other.tolist() == ['s2']
    assert result.intersection_first_frame.tolist() == [50]
    assert result.intersection_last_frame.tolist() == [50]
