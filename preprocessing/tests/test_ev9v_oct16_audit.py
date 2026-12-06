"""Synthetic corruption and explicit incomplete-status audit tests."""
import csv
import pytest
from echo_fov.ev9v_oct16.render import verify_video
from echo_fov.ev9v_oct16.audit import summaries, audit_row
from echo_fov.ev9v_oct16.manifest import FIELDS


def test_corrupted_output_detected(tmp_path):
    path=tmp_path/'corrupt.mp4'; path.write_bytes(b'not a video')
    with pytest.raises(OSError):
        verify_video(path,dict(fps=25,frame_count=10,duration_seconds=.4),dict(fps_tolerance=.01))


def test_status_and_shape_summaries_include_failures(tmp_path):
    rows=[]
    for i,shape in enumerate(['sector','square','unknown']):
        row=dict.fromkeys(FIELDS,'')
        row.update(video_id=str(i),selected_geometry=shape,analysis_status='failed' if i==2 else 'complete',
                   render_status='blocked' if i==2 else 'complete',audit_status='pending',review_required=i>0)
        rows.append(row)
    assert summaries(rows,dict(output_root=str(tmp_path),expected_video_count=3))
    with (tmp_path/'manifests/ev9v_oct16_shape_summary.csv').open() as stream:
        counts={r['category']:int(r['count']) for r in csv.DictReader(stream)}
    assert counts['square']==1 and counts['review required']==2 and counts['analysis failure']==1
    with pytest.raises(ValueError,match='Upstream'): audit_row(rows[2],{})
