import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import ev9v_full_common as full
from run_fastsam_full import load_status, checkpoint


def frames():
    yy,xx=np.mgrid[:96,:128]
    mask=(yy>=10)&(abs(xx-64)<=yy-10)&((xx-64)**2+(yy-10)**2<78**2)
    rng=np.random.default_rng(325)
    result=[]
    for _ in range(9):
        image=np.zeros((96,128,3),np.uint8)
        values=rng.integers(15,180,int(mask.sum()),dtype=np.uint8)
        image[mask]=values[:,None]
        result.append(image)
    return result


def cfg(method):
    return dict(method=method,algorithm_version=full.VERSIONS[method],sample_frames=5,seed=325,
        layout_iou=.55,layout_window_radius=2,min_area=.08,max_area=.85,candidate_threshold=.48,
        image_size=512,confidence=.25,boundary_band_px=3,consensus_threshold=.5,
        write_masked_video=True,config_sha256='test-config',manifest_sha256='test-manifest',code_sha256='test-code')


def make_video(tmp_path):
    path=tmp_path/'source.avi'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),24.,(128,96))
    assert writer.isOpened()
    for frame in frames():
        writer.write(frame)
    writer.release()
    return dict(video_id='unique',relative_path='nested/source.avi',absolute_input_path=str(path),
        frame_count=9,fps=24.,height=96,width=128,duration=9/24,file_size=path.stat().st_size,view_label='SYNTHETIC',metadata_error='')


def test_v2_cannot_call_v3_boundary_estimator(monkeypatch):
    def forbidden(*a,**k):
        raise AssertionError('V3 estimator invoked from V2')
    monkeypatch.setattr(full.boundary,'estimate_boundaries',forbidden)
    field=full.prepare_segment('v2',frames(),cfg('v2'))
    result=full.finalize_segment('v2',field,[np.zeros_like(field['mask'])]*5,cfg('v2'))
    assert result['info']['geometry_only_fallback']
    assert field['fit']['family'] in {'sector','truncated_sector','trapezoid','rectangle'}


def test_v3_cannot_use_v2_geometry_fallback(monkeypatch):
    def forbidden(*a,**k):
        raise AssertionError('V2 geometry fit invoked from V3')
    monkeypatch.setattr(full.geo,'fit_fan_geometry',forbidden)
    field=full.prepare_segment('v3',frames(),cfg('v3'))
    result=full.finalize_segment('v3',field,[np.zeros_like(field['mask'])]*5,cfg('v3'))
    assert result['info']['geometry_fallback'] is False
    assert result['info']['fastsam_used'] is False
    assert np.array_equal(result['final'],field['mask'])


@pytest.mark.parametrize('method',['v2','v3'])
def test_compact_outputs_verified_and_tampering_detected(tmp_path,monkeypatch,method):
    row=make_video(tmp_path)
    out=tmp_path/method
    config=cfg(method)
    monkeypatch.setattr(full,'predict_candidates',lambda *a,**k:([],set()))
    quality=full.process_video(row,out,method,config,None,'cpu')
    assert quality['method']==method
    full.mark_complete(row,out,config)
    assert full.verify_outputs(row,out,config)==(True,'')
    assert not (out/'candidate_diagnostics').exists()
    assert len(list((out/'representative_frames').glob('*.png')))==3
    assert (out/'masked_video.mp4').exists()
    assert not full.verify_outputs(row,out,dict(config,config_sha256='changed'))[0]
    maskpath=out/'segments/segment_000/final_mask.png'
    mask=cv2.imread(str(maskpath),0)
    mask[0,0]=255
    cv2.imwrite(str(maskpath),mask)
    assert not full.verify_outputs(row,out,config)[0]


def test_manifest_rejects_duplicates_and_unsafe_paths(tmp_path):
    base=dict(video_id='a',relative_path='foo/a.mp4',absolute_input_path='/input/foo/a.mp4')
    p=tmp_path/'manifest.csv'
    full.write_csv(p,[base,base])
    with pytest.raises(ValueError,match='unique'):
        full.load_manifest(p)
    full.write_csv(p,[dict(base,relative_path='../a.mp4')])
    with pytest.raises(ValueError,match='Unsafe'):
        full.load_manifest(p)


def test_status_checkpoint_preserves_failures_and_resume_identity(tmp_path):
    manifest=[dict(video_id='a',relative_path='a.mp4',absolute_input_path='/a.mp4'),
              dict(video_id='b',relative_path='nested/a.mp4',absolute_input_path='/nested/a.mp4')]
    rows=load_status(tmp_path,'v2',manifest)
    rows[0].update(processing_status='completed',processing_seconds=2.5)
    rows[1].update(processing_status='failed_with_reason',failure_message='unreadable input',processing_seconds=1.)
    summary=checkpoint(tmp_path,'v2',rows,{})
    assert summary['completed']==summary['failed']==1 and summary['pending']==0
    assert summary['total_processing_seconds']==3.5
    restored=load_status(tmp_path,'v2',manifest)
    assert restored[1]['failure_message']=='unreadable input'
    assert len(full.read_csv(tmp_path/'v2_failures.csv'))==1
    with pytest.raises(AssertionError,match='differs'):
        load_status(tmp_path,'v2',list(reversed(manifest)))


def test_mask_lookup_uses_original_frame_segment_bounds(tmp_path):
    a=np.zeros((8,10),bool); a[:,2:6]=True
    b=np.zeros((8,10),bool); b[:,4:9]=True
    for i,mask in enumerate([a,b]):
        full.save_image(tmp_path/'segments'/f'segment_{i:03d}'/'final_mask.png',mask.astype('uint8')*255)
    segments=[dict(segment_id=0,start_frame=0,end_frame_exclusive=7),dict(segment_id=1,start_frame=7,end_frame_exclusive=20)]
    assert np.array_equal(full.mask_at(tmp_path,segments,6),a)
    assert np.array_equal(full.mask_at(tmp_path,segments,7),b)
    with pytest.raises(ValueError,match='No segment'):
        full.mask_at(tmp_path,segments,20)


def test_interrupted_run_keeps_nonterminal_video_explicit(tmp_path):
    manifest=[dict(video_id='a',relative_path='a.mp4',absolute_input_path='/a.mp4')]
    rows=load_status(tmp_path,'v3',manifest)
    rows[0]['processing_status']='processing'
    summary=checkpoint(tmp_path,'v3',rows,{})
    assert summary['pending']==1
    assert load_status(tmp_path,'v3',manifest)[0]['processing_status']=='processing'
