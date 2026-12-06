"""Pure status-policy and frozen-manifest integrity tests."""
import json
import pytest
from echo_fov.ev9v_oct16.models import should_run, atomic_json
from echo_fov.ev9v_oct16.manifest import FIELDS, write_rows, identity, load_rows, manifest_path
from echo_fov.ev9v_oct16.subset import resolve_subset


def test_resume_revalidates():
    assert not should_run('complete',resume=True,valid=True)
    assert should_run('complete',resume=True,valid=False)
    assert should_run('running',resume=True)
    assert should_run('complete',force=True,valid=True)
    with pytest.raises(ValueError): should_run('complete')


def test_retry_failed_does_not_start_pending():
    for status in ['failed','blocked','running']:
        assert should_run(status,retry_failed=True)
    assert not should_run('pending',retry_failed=True)
    assert not should_run('complete',retry_failed=True,valid=True)


def test_subset_legacy_ids_resolve_by_exact_paths(tmp_path):
    rows=[dict(video_id='new-id',input_path='/synthetic/a.mp4',relative_input_path='a.mp4')]
    subset=tmp_path/'subset.csv'
    subset.write_text('video_id,input_path\nlegacy-id,/synthetic/a.mp4\n')
    assert resolve_subset(subset,rows)==['new-id']
    subset.write_text('video_id\nnew-id\nnew-id\n')
    with pytest.raises(ValueError,match='unique'): resolve_subset(subset,rows)
    subset.write_text('input_path\n/synthetic/missing.mp4\n')
    with pytest.raises(ValueError,match='absent'): resolve_subset(subset,rows)


def test_frozen_manifest_samples_and_status_integrity(tmp_path):
    cfg=dict(output_root=str(tmp_path))
    row=dict.fromkeys(FIELDS,'')
    row.update(video_id='synthetic',input_path='/synthetic/never-open.mp4',relative_input_path='A/f.mp4',
               output_path=str(tmp_path/'videos/A/f.mp4'),sampled_frame_indices='[0, 1]',
               frame_count='2',sample_count='2',analysis_status='pending',render_status='pending',audit_status='pending')
    path=manifest_path(cfg); write_rows(path,[row])
    atomic_json(path.with_suffix('.frozen.json'),{'identity_sha256':identity([row])})
    assert load_rows(cfg)[0]['analysis_status']=='pending'
    row['analysis_status']='complete'; write_rows(path,[row])
    assert load_rows(cfg)[0]['analysis_status']=='complete'
    row['sampled_frame_indices']='[0]'; write_rows(path,[row])
    with pytest.raises(ValueError,match='Frozen'): load_rows(cfg)
