import importlib.util
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('fastsam_runner', Path(__file__).parents[1]/'scripts/run_fastsam_fan.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_recursive_extensions_and_collisions(tmp_path):
    for name in ['a/same.mp4', 'b/same.mp4', 'b/X.AVI', 'b/y.mov', 'z.mkv', 'bad.txt']:
        p = tmp_path/name
        p.parent.mkdir(exist_ok=True)
        p.touch()
    files = runner.discover(tmp_path)
    assert len(files) == 5
    assert len({p.relative_to(tmp_path).as_posix() for p in files}) == 5


def test_selection_reproducible_balanced_and_exact():
    rows = [dict(video_id=f'{label}-{i}', view_label=label, duration=i) for label in ['A4C', 'PLAX', 'OTHER', 'DOPPLER'] for i in range(30)]
    a = runner.select(rows, 20, 325)
    assert a == runner.select(rows, 20, 325)
    assert a != runner.select(rows, 20, 326)
    assert len({r['video_id'] for r in a}) == 20
    assert all(sum(r['view_label'] == label for r in a) == 5 for label in ['A4C', 'PLAX', 'OTHER', 'DOPPLER'])
    assert any(r['duration'] < 10 for r in a) and any(r['duration'] >= 20 for r in a)
    with pytest.raises(ValueError):
        runner.select(rows[:19], 20, 325)


def test_sampling_first_middle_last(tmp_path):
    path = tmp_path/'test.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 48))
    for i in range(40):
        writer.write(np.full((48, 64, 3), i*5, np.uint8))
    writer.release()
    indices, frames, count = runner.sample_video(path, 8)
    assert count == 40 and len(frames) == 8
    assert {0, 20, 39} <= set(indices)


def test_unlabelled_selection_is_seeded_random():
    import random
    rows = [dict(video_id=str(i), view_label='', duration=i) for i in range(100)]
    expected = [r['video_id'] for r in random.Random(325).sample(rows, 20)]
    assert [r['video_id'] for r in runner.select(rows, 20, 325)] == expected


def test_persistent_change_and_isolated_outlier():
    a = np.zeros((32, 32), bool)
    b = a.copy()
    a[2:20, 2:15] = True
    b[2:20, 17:30] = True
    assert runner.stable_segments([a, a, b, b, b], .55) == [(0, 2), (2, 5)]
    assert runner.stable_segments([a, a, b, a, a], .55) == [(0, 5)]


def test_area_rejection_and_dynamic_coverage():
    cfg = {'min_area': .08, 'max_area': .85}
    evidence = np.zeros((30, 30), float)
    evidence[5:25, 5:25] = 1
    good = evidence.astype(bool)
    assert runner.candidate_score(np.ones_like(good), evidence, None, cfg)['score'] == 0
    score = runner.candidate_score(good, evidence, good, cfg)
    assert score['dynamic_coverage'] == 1 and score['score'] > .8


@pytest.mark.parametrize('model_mode',['valid','disabled','raises'])
def test_end_to_end_fake_model_and_resume_corruption(tmp_path,monkeypatch,model_mode):
    import torch
    import echo_fov.fastsam_geometry as legacy_geometry
    def forbidden_template(*args,**kwargs):
        raise AssertionError('Current pipeline must never fit idealized geometry')
    monkeypatch.setattr(legacy_geometry,'fit_fan_geometry',forbidden_template)
    video = tmp_path/'input.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 48))
    rng = np.random.default_rng(325)
    for i in range(12):
        image = np.zeros((48, 64, 3), np.uint8)
        image[8:40, 10:54] = rng.integers(20, 220, (32, 44, 3), dtype=np.uint8)
        writer.write(image)
    writer.release()
    def fake(frame, **kwargs):
        assert torch.is_inference_mode_enabled()
        if model_mode=='raises':
            raise RuntimeError('Synthetic unavailable FastSAM')
        mask = np.zeros((1, 48, 64), np.float32)
        mask[:, 8:40, 10:54] = 1
        return [SimpleNamespace(masks=SimpleNamespace(data=torch.tensor(mask)))]
    row = dict(video_id='test', input_path=str(video),relative_input_path='nested/input.avi',output_path=str(tmp_path/'out'), **runner.metadata(video))
    cfg = dict(image_size=64, confidence=.25, candidate_threshold=.48, min_area=.08, max_area=.85, layout_iou=.55, consensus_threshold=.5)
    previous=tmp_path/'previous'/'videos'/'nested'/'input.avi'
    old_mask=np.zeros((48,64),np.uint8)
    old_mask[12:38,15:50]=255
    runner.save_image(previous/'segments'/'segment_000'/'cleaned_consensus_mask.png',old_mask)
    runner.write_csv(previous/'segment_summary.csv',[dict(segment_id=0,start_frame=0,end_frame_exclusive=12)])
    cfg['previous_output']=str(tmp_path/'previous')
    quality = runner.process(row, None if model_mode=='disabled' else fake, cfg, SimpleNamespace(sample_frames=5, device='cpu', output_level='full'))
    assert quality['usable_mask'] and quality['temporal_segments'] == 1
    assert quality['geometry_fallback'] is False
    assert quality['boundary_method']=='independent_temporal_median_boundaries'
    if model_mode!='valid':
        assert quality['no_usable_candidate_proportion']==1
        assert quality['evidence_only_segments']==1
    assert np.array_equal(cv2.imread(str(tmp_path/'out'/'previous_v2_masks'/'000000.png'),0),old_mask)
    assert (tmp_path/'out'/'segments'/'segment_000'/'boundary_estimates.csv').exists()
    assert not (tmp_path/'out'/'segments'/'segment_000'/'geometry_fit.json').exists()
    assert runner.verified(row, 'full')
    (tmp_path/'out'/'segments'/'segment_000'/'cleaned_consensus_mask.png').write_bytes(b'broken')
    assert not runner.verified(row, 'full')


def test_review_entries_preserved(tmp_path):
    rows = [dict(video_id='test', output_path=str(tmp_path/'video'), relative_input_path='video.avi', view_label='A4C', processing_status='failed_with_documented_reason', failure_message='decode failure')]
    runner.aggregate(tmp_path, rows, 100)
    path = tmp_path/'ev9v_pilot_manual_review.csv'
    review = runner.read_csv(path)
    review[0]['notes'] = 'human observation'
    runner.write_csv(path, review)
    runner.aggregate(tmp_path, rows, 100)
    assert runner.read_csv(path)[0]['notes'] == 'human observation'


def test_external_manifest_preserves_local_resume_state_and_selection(tmp_path):
    source=tmp_path/'v1.csv'
    destination=tmp_path/'v2.csv'
    original=[dict(video_id='same',relative_input_path='nested/video.mp4',processing_status='completed')]
    runner.write_csv(source,original)
    local=[dict(original[0],processing_status='failed_with_documented_reason')]
    runner.write_csv(destination,local)
    assert runner.load_pilot_records(source,destination)==local
    runner.write_csv(destination,[dict(local[0],video_id='different')])
    with pytest.raises(ValueError,match='differs'):
        runner.load_pilot_records(source,destination)
