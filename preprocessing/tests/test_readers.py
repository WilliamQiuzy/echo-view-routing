"""The three readers on small recordings made in a temporary folder; no dataset is needed."""
import cv2
import nibabel as nib
import numpy as np
import pytest
from PIL import Image

from echo_fov.readers import read_camus_half_sequence, read_echonet_video, read_ev9v_clip


def test_ev9v_reader_numeric_sequence(tmp_path):
    clip_dir = tmp_path / 'clip'
    clip_dir.mkdir()
    for number in (10, 2, 1):                       # written out of order; "10" sorts before "2" as text
        Image.fromarray(np.full((48, 64), number * 20, np.uint8)).save(clip_dir / f'{number}.jpg')
    frames, frame_ids, names = read_ev9v_clip(clip_dir)
    assert frames.ndim == 3
    assert frames.shape == (3, 48, 64)
    assert frames.shape[0] == len(frame_ids) == len(names)
    assert frame_ids == sorted(frame_ids) == [1, 2, 10]
    assert [int(round(float(frame.mean()) / 20)) for frame in frames] == [1, 2, 10]


def test_camus_reader_reads_half_sequence(tmp_path):
    array = np.random.default_rng(0).integers(0, 255, size=(40, 30, 5)).astype(np.uint8)   # CAMUS order: height, width, time
    nifti_path = tmp_path / 'patient9999_4CH_half_sequence.nii.gz'
    nib.save(nib.Nifti1Image(array, np.eye(4)), str(nifti_path))
    info = read_camus_half_sequence(nifti_path)
    assert info['array'].ndim == 3
    assert info['array'].size > 0
    assert info['native_shape'] == info['array'].shape == (40, 30, 5)
    assert info['time_axis'] == 2
    assert info['axis_mapping']['output_shape'][0] == info['native_shape'][2]
    assert np.array_equal(info['array'], array)


def test_echonet_reader_decodes_avi(tmp_path):
    avi_path = tmp_path / 'clip.avi'
    writer = cv2.VideoWriter(str(avi_path), cv2.VideoWriter_fourcc(*'MJPG'), 30.0, (112, 112))
    if not writer.isOpened():
        pytest.skip('this OpenCV build cannot write Motion JPEG')
    for level in (40, 120, 200):
        writer.write(np.full((112, 112, 3), level, np.uint8))
    writer.release()
    frames = read_echonet_video(avi_path)
    assert frames.ndim == 4
    assert frames.shape == (3, 112, 112, 3)
    assert frames.dtype == np.uint8
    assert [int(round(float(frame.mean()) / 40)) for frame in frames] == [1, 3, 5]


def test_readers_name_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_camus_half_sequence(tmp_path / 'absent.nii.gz')
    with pytest.raises(FileNotFoundError):
        read_echonet_video(tmp_path / 'absent.avi')
