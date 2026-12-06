"""The side-by-side picture of one recording under the project's inputs, on a small synthetic recording."""
import csv
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'compare_inputs.py'
spec = importlib.util.spec_from_file_location('compare_inputs', SCRIPT)
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)

TILE_HEIGHT, TILE_WIDTH = compare.PANEL + 28, compare.PANEL
FRAMES = 12
RED = [60 + 15 * index for index in range(FRAMES)]          # the disc's red level in frame 0, 1, ...


def recording(path: Path, moving: bool = True, size=(160, 120)) -> Path:
    """A red disc whose brightness rises from frame to frame (a "field"), on a black frame with a fixed white mark."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 30.0, size)
    if not writer.isOpened():
        pytest.skip('this OpenCV build cannot write Motion JPEG')
    for index in range(FRAMES):
        frame = np.zeros((size[1], size[0], 3), np.uint8)
        cv2.circle(frame, (size[0] // 2, size[1] // 2), 40, (20, 20, RED[index] if moving else RED[0]), -1)   # OpenCV order: blue, green, red
        cv2.rectangle(frame, (2, 2), (12, 8), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return path


def centre_of(sheet: np.ndarray, row: int, column: int) -> np.ndarray:
    """The pixel at the middle of one tile's picture (the disc's centre in every column)."""
    return sheet[row * TILE_HEIGHT + compare.PANEL // 2, column * TILE_WIDTH + compare.PANEL // 2].astype(int)


def test_the_centre_crop_and_the_grey_levels_are_the_released_rules():
    released = pytest.importorskip('echoview.frames')
    rng = np.random.default_rng(0)
    for height, width in ((480, 640), (600, 800), (708, 1016), (300, 200), (224, 224)):
        frame = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
        crop = compare.centre_crop(frame)
        assert np.array_equal(crop, released.crop_uint8(Image.fromarray(frame)))
        assert np.array_equal(compare.to_grey(crop), released.to_grey(crop))


def test_the_centre_crop_is_224_square_and_grey_has_equal_channels():
    assert compare.centre_crop(np.zeros((480, 640, 3), np.uint8)).shape == (224, 224, 3)
    assert compare.centre_crop(np.zeros((100, 300, 3), np.uint8)).shape == (224, 224, 3)
    grey = compare.to_grey(np.array([[[10, 20, 40]]], np.uint8))
    assert grey.tolist() == [[[23, 23, 23]]]


def test_the_video_is_read_in_file_order_as_red_green_blue(tmp_path):
    frames = compare.read_video(recording(tmp_path / 'clip.avi'))
    assert len(frames) == FRAMES
    for index in (0, 5, 11):
        red, green, blue = frames[index][60, 80].astype(int)
        assert abs(red - RED[index]) <= 12 and red > blue + 25 and abs(green - blue) <= 12


def test_dynamic_pixel_keeps_the_changing_disc_and_blacks_the_fixed_mark(tmp_path):
    frames = compare.read_video(recording(tmp_path / 'clip.avi'))
    masked, summary = compare.dynamic_pixel(frames)
    assert summary['status'] == 'success'
    assert masked.shape == (len(frames), 120, 160, 3)
    assert masked[-1, 60, 80, 0] > 180                    # the centre of the disc is kept
    assert masked[:, :12, :16].max() == 0                 # the fixed white mark is outside the mask
    assert frames[0][5, 6].min() > 200                    # and it was in the source


def test_a_recording_without_change_gives_no_field(tmp_path, capsys):
    frames = compare.read_video(recording(tmp_path / 'still.avi', moving=False))
    masked, summary = compare.dynamic_pixel(frames)
    assert masked is None and summary['status'] == 'failure'
    out = tmp_path / 'sheet.jpg'
    assert compare.main([str(tmp_path / 'still.avi'), '--out', str(out), '--skip-hybrid']) == 0
    with Image.open(out) as image:
        assert centre_of(np.asarray(image), 1, 2).max() < 12       # the dynamic-pixel tile stays black


def test_every_tile_shows_its_own_frame_and_its_own_input(tmp_path, monkeypatch, capsys):
    rendered = [np.full((224, 224, 3), level, np.uint8) for level in (50, 100, 150, 200)]
    row = {'selected_geometry': 'sector', 'review_required': 'False', 'review_reason': ''}
    monkeypatch.setattr(compare, 'hybrid', lambda video, config, work: (rendered, row))
    out = tmp_path / 'out' / 'sheet.jpg'
    assert compare.main([str(recording(tmp_path / 'clip.avi')), '--out', str(out)]) == 0
    with Image.open(out) as image:
        assert image.size == (4 * TILE_WIDTH, 3 * TILE_HEIGHT)
        sheet = np.asarray(image)
    for line, index in enumerate((0, 5, 11)):
        source, crop, dynamic = (centre_of(sheet, line, column) for column in (0, 1, 2))
        assert abs(source[0] - RED[index]) <= 14 and source[0] > source[2] + 25            # the source frame, red where it is red
        assert abs(dynamic[0] - RED[index]) <= 14 and dynamic[0] > dynamic[2] + 25         # the same frame under the mask
        assert max(crop) - min(crop) <= 6 and abs(crop[0] - (RED[index] + 40) // 3) <= 8   # the released input is grey
    assert [int(round(centre_of(sheet, line, 3)[0] / 50)) for line in range(3)] == [1, 2, 4]   # rendered frames 0, 1 and 3 of 4
    text = capsys.readouterr().out
    assert 'dynamic pixel keeps' in text and 'hybrid: geometry sector' in text


def test_the_picture_without_the_hybrid_column(tmp_path):
    out = tmp_path / 'sheet.jpg'
    assert compare.main([str(recording(tmp_path / 'clip.avi')), '--out', str(out), '--skip-hybrid']) == 0
    with Image.open(out) as image:
        assert image.size == (3 * TILE_WIDTH, 3 * TILE_HEIGHT)


def test_frames_are_taken_at_the_first_middle_and_last_position():
    assert compare.positions(1) == [0, 0, 0]
    assert compare.positions(4) == [0, 1, 3]
    assert compare.positions(12) == [0, 5, 11]


def test_something_that_is_not_a_video_is_refused(tmp_path, capsys):
    text = tmp_path / 'notes.txt'
    text.write_text('x')
    assert compare.main([str(text), '--out', str(tmp_path / 'sheet.jpg')]) == 2
    assert compare.main([str(tmp_path / 'absent.mp4'), '--out', str(tmp_path / 'sheet.jpg')]) == 2
    assert 'not a video file' in capsys.readouterr().err


# ---- the hybrid column: the pipeline's three stages, with the pipeline itself replaced

def project(tmp_path: Path, with_checkpoint: bool = True) -> Path:
    """A stand-in for this folder: a configuration and, beside the folder of configurations, a checkpoint."""
    root = tmp_path / 'project'
    (root / 'configs').mkdir(parents=True)
    (root / 'configs' / 'c.yaml').write_text(yaml.safe_dump({'checkpoint': 'FastSAM-s.pt', 'input_root': 'data/ev9v', 'output_root': 'out', 'review_root': 'review'}))
    if with_checkpoint:
        (root / 'FastSAM-s.pt').write_bytes(b'weights')
    return root / 'configs' / 'c.yaml'


def stand_in_pipeline(monkeypatch, tmp_path, fail_at=None, render_status='complete'):
    """Replaces the pipeline's entry. It checks what it is given and, at the render stage, leaves a manifest and a video."""
    import echo_fov.ev9v_oct16.pipeline as pipeline
    calls = []

    def main(argv):
        stage, flag, path = argv
        assert flag == '--config'
        settings = yaml.safe_load(Path(path).read_text())
        roots = [Path(settings[key]) for key in ('input_root', 'output_root', 'review_root', 'checkpoint')]
        calls.append({'stage': stage, 'config': Path(path), 'absolute': all(root.is_absolute() for root in roots),
                      'recordings': sorted(p.name for p in (roots[0] / 'recordings').iterdir()), 'settings': settings})
        if stage == fail_at:
            return 1
        if stage == 'render':
            (roots[1] / 'videos').mkdir(parents=True)
            video = recording(roots[1] / 'videos' / 'clip__id.avi')
            manifest = roots[1] / 'manifests' / 'ev9v_oct16_manifest.csv'
            manifest.parent.mkdir(parents=True)
            with manifest.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=['video_id', 'output_path', 'render_status', 'analysis_status', 'warning_message'])
                writer.writeheader()
                writer.writerow({'video_id': 'id', 'output_path': str(video), 'render_status': render_status, 'analysis_status': 'complete',
                                 'warning_message': '' if render_status == 'complete' else 'render: the encoder stopped'})
        return 0
    monkeypatch.setattr(pipeline, 'main', main)
    return calls


def test_the_hybrid_column_runs_the_three_stages_in_a_work_folder_given_relative_to_elsewhere(tmp_path, monkeypatch):
    config = project(tmp_path)
    calls = stand_in_pipeline(monkeypatch, tmp_path)
    recording(tmp_path / 'clip.avi')
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    (elsewhere / 'wk').mkdir()
    frames, row = compare.hybrid(Path('../clip.avi'), config, Path('wk'))
    assert [call['stage'] for call in calls] == ['manifest', 'analyze', 'render']
    assert all(call['absolute'] and call['recordings'] == ['clip.avi'] for call in calls)
    assert all(call['config'].parent == config.parent for call in calls)            # beside the real configuration ...
    assert sorted(p.name for p in config.parent.iterdir()) == ['c.yaml']            # ... and gone afterwards
    assert Path(calls[0]['settings']['output_root']) == (elsewhere / 'wk' / 'processed').resolve()
    assert calls[0]['settings']['expected_video_count'] == 1
    assert len(frames) == FRAMES and row['render_status'] == 'complete'
    assert not (config.parent.parent / 'wk').exists()                               # nothing is written into the code's folder


def test_a_failed_stage_is_reported_and_leaves_no_configuration(tmp_path, monkeypatch, capsys):
    config = project(tmp_path)
    stand_in_pipeline(monkeypatch, tmp_path, fail_at='analyze')
    out = tmp_path / 'sheet.jpg'
    assert compare.main([str(recording(tmp_path / 'clip.avi')), '--out', str(out), '--config', str(config), '--work', str(tmp_path / 'wk')]) == 1
    assert 'stage analyze' in capsys.readouterr().err
    assert sorted(p.name for p in config.parent.iterdir()) == ['c.yaml']
    assert not out.exists()


def test_a_recording_that_was_not_rendered_is_an_error(tmp_path, monkeypatch, capsys):
    config = project(tmp_path)
    stand_in_pipeline(monkeypatch, tmp_path, render_status='failed')
    out = tmp_path / 'sheet.jpg'
    assert compare.main([str(recording(tmp_path / 'clip.avi')), '--out', str(out), '--config', str(config)]) == 1
    assert 'the encoder stopped' in capsys.readouterr().err
    assert not out.exists()


def test_a_work_folder_that_is_not_empty_is_refused(tmp_path, monkeypatch, capsys):
    config = project(tmp_path)
    calls = stand_in_pipeline(monkeypatch, tmp_path)
    work = tmp_path / 'wk'
    work.mkdir()
    (work / 'kept.txt').write_text('x')
    assert compare.main([str(recording(tmp_path / 'clip.avi')), '--out', str(tmp_path / 'sheet.jpg'), '--config', str(config), '--work', str(work)]) == 1
    assert 'not empty' in capsys.readouterr().err
    assert calls == [] and sorted(p.name for p in work.iterdir()) == ['kept.txt']


def test_a_missing_checkpoint_is_named(tmp_path, capsys):
    config = project(tmp_path, with_checkpoint=False)
    out = tmp_path / 'sheet.jpg'
    assert compare.main([str(recording(tmp_path / 'clip.avi')), '--out', str(out), '--config', str(config)]) == 1
    assert 'fetch_fastsam.py' in capsys.readouterr().err
    assert not out.exists()


def test_a_missing_package_is_named(tmp_path, monkeypatch, capsys):
    def no_package(video, config, work):
        raise ModuleNotFoundError("No module named 'ultralytics'")
    monkeypatch.setattr(compare, 'hybrid', no_package)
    assert compare.main([str(recording(tmp_path / 'clip.avi')), '--out', str(tmp_path / 'sheet.jpg')]) == 1
    error = capsys.readouterr().err
    assert 'ultralytics' in error and '--skip-hybrid' in error
