"""Synthetic-only render integration tests for later explicit execution."""
import shutil
from pathlib import Path
import cv2
import numpy as np
import pytest
from echo_fov.ev9v_oct16.crop import plan_crop
from echo_fov.ev9v_oct16.render import render_video, verify_video


def synthetic_video(tmp_path):
    source=tmp_path/'synthetic.avi'
    writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'MJPG'),12.5,(64,48))
    if not writer.isOpened(): pytest.skip('MJPG encoder unavailable')
    for i in range(7):
        frame=np.zeros((48,64,3),np.uint8); frame[8:40,16:48]=(i*20,80,160)
        writer.write(frame)
    writer.release()
    mask=np.zeros((48,64),bool); mask[8:40,16:48]=True
    row=dict(video_id='synthetic',input_path=str(source),output_path=str(tmp_path/'videos/out.mp4'),
             width=64,height=48,fps=12.5,frame_count=7,duration_seconds=7/12.5)
    meta=dict(crop=plan_crop([mask]),segments=[dict(start_frame=0,end_frame_exclusive=7)])
    cfg=dict(output_root=str(tmp_path),ffmpeg='ffmpeg',output_size=224,output_codec='libx264',output_crf=18,
             fps_tolerance=.01,duration_tolerance_seconds=.02)
    (tmp_path/'logs').mkdir()
    return row,meta,[mask],cfg


def test_frame_count_fps_and_atomic_output(tmp_path):
    if not shutil.which('ffmpeg'): pytest.skip('FFmpeg required')
    row,meta,masks,cfg=synthetic_video(tmp_path)
    result=render_video(row,meta,masks,cfg)
    assert result['frame_count']==7 and abs(result['fps']-12.5)<.01
    assert Path(row['output_path']).is_file()
    assert not list((tmp_path/'videos').glob('*.partial.mp4'))
    assert verify_video(row['output_path'],row,cfg)['width']==224


def test_failure_does_not_publish_partial(tmp_path,monkeypatch):
    row,meta,masks,cfg=synthetic_video(tmp_path)
    target=Path(row['output_path']); target.parent.mkdir(); target.write_bytes(b'previous result')
    def fail(*args,**kwargs): raise OSError('synthetic encoder startup failure')
    monkeypatch.setattr('echo_fov.ev9v_oct16.render.subprocess.Popen',fail)
    with pytest.raises(OSError): render_video(row,meta,masks,cfg)
    assert target.read_bytes()==b'previous result'
    assert not list(target.parent.glob('*.partial.mp4'))
