import numpy as np
import pytest
from PIL import Image
from echo_fov.dynamic_pixels import (sample_even_frames, compute_temporal_motion, build_dynamic_mask,
    fill_holes, clean_mask, largest_component, export_mask_png, apply_mask, assess_quality)


def test_sampling():
    assert sample_even_frames(4) == [0,1,2,3]
    indices = sample_even_frames(101)
    assert len(indices) == len(set(indices)) == 64
    assert indices[0] == 0 and indices[-1] == 100
    assert set(np.diff(indices)) == {1,2}
    with pytest.raises(ValueError): sample_even_frames(0)


def test_motion_and_threshold_native_shape():
    frames = np.zeros((3,20,30),np.uint8)
    frames[1,3:17,3:15] = 12
    frames[2,3:17,15:27] = 13
    original = frames.copy()
    motion, indices = compute_temporal_motion(frames)
    assert indices == [0,1,2]
    np.testing.assert_array_equal(motion, frames.max(0))
    mask, summary, stages = build_dynamic_mask(frames)
    assert mask.shape == (20,30) and mask.dtype == bool
    assert not stages['threshold_mask'][5,5] and stages['threshold_mask'][5,20]
    np.testing.assert_array_equal(frames, original)


def test_scale_validation():
    with pytest.raises(ValueError, match='verified'):
        compute_temporal_motion(np.zeros((2,4,4),np.float32))
    with pytest.raises(ValueError, match='finite'):
        compute_temporal_motion(np.full((2,4,4),256.),intensity_scale='0-255')
    with pytest.raises(ValueError):
        compute_temporal_motion(np.full((2,4,4),np.nan),intensity_scale='0-255')


def test_noise_and_largest_component():
    raw = np.zeros((50,50),bool)
    raw[5:25,5:25] = True; raw[35:43,35:43] = True; raw[30,2] = True
    clean = clean_mask(raw)
    assert not clean[30,2]
    largest = largest_component(clean)
    assert largest[10,10] and not largest[38,38]


def test_hole_fill_with_foreground_at_origin():
    mask = np.zeros((20,20),bool); mask[:15,:15] = True; mask[4:8,4:8] = False
    filled = fill_holes(mask)
    assert filled[5,5] and not filled[19,19]


def test_empty_failure():
    mask, summary, _ = build_dynamic_mask(np.zeros((3,20,20),np.uint8))
    assert mask is None and summary['status']=='failure' and summary['failure_reason']


def test_png_round_trip(tmp_path):
    mask = np.eye(8,dtype=bool); path = tmp_path/'mask.png'
    exported = export_mask_png(mask,path)
    assert exported.dtype == np.uint8 and set(np.unique(exported)) == {0,255}
    np.testing.assert_array_equal(np.array(Image.open(path))>0,mask)


def test_original_pixels_preserved_including_static_holes():
    frames = np.full((2,20,20,3),37,np.uint8); mask=np.eye(20,dtype=bool)
    masked = apply_mask(frames,mask)
    assert (masked[:,mask]==37).all() and (masked[:,~mask]==0).all()
    assert (frames==37).all()


def test_quality_visible_static_extension():
    frames=np.zeros((2,80,80),np.uint8)
    frames[:,10:70,10:70]=30; frames[1,10:70,10:40]=100
    mask,_,stages=build_dynamic_mask(frames)
    qa,_=assess_quality(frames,stages['temporal_motion_map'],mask)
    assert qa['missing_static_visible_fraction']>.4
    assert qa['review_status']=='suspected_bad_extraction'
