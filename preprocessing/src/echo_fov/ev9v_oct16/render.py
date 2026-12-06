"""Streaming color render through FFmpeg, verified before atomic publication."""
import json
import os
import subprocess
from pathlib import Path
import cv2
from .crop import transform_frame


def verify_video(path,row,cfg):
    cap=cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened(): raise IOError('Output cannot be opened')
        fps=float(cap.get(cv2.CAP_PROP_FPS))
        if abs(fps-float(row['fps']))>cfg['fps_tolerance']: raise IOError('FPS mismatch')
        count=0
        while True:
            ok,frame=cap.read()
            if not ok: break
            if frame.shape!=(224,224,3): raise IOError('Output dimension/channel mismatch')
            count+=1
        if count!=int(row['frame_count']): raise IOError(f'Frame-count mismatch: {count}')
        if abs(count/fps-float(row['duration_seconds']))>max(cfg['duration_tolerance_seconds'],1/float(row['fps'])):
            raise IOError('Duration mismatch')
    finally:
        cap.release()
    # A strict decoder pass catches corruption that OpenCV may conceal.
    subprocess.run([cfg['ffmpeg'],'-v','error','-xerror','-err_detect','explode','-i',str(path),
                    '-map','0:v:0','-f','null','-'],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,check=True)
    return dict(frame_count=count,fps=fps,width=224,height=224,duration_seconds=count/fps)


def render_video(row,metadata,masks,cfg):
    target=Path(row['output_path']); target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_name(target.stem+'.partial.mp4')
    log=Path(cfg['output_root'])/'logs'/f"{row['video_id']}_ffmpeg.log"
    command=[cfg['ffmpeg'],'-y','-v','error','-f','rawvideo','-pixel_format','bgr24','-video_size','224x224',
             '-framerate',str(row['fps']),'-i','pipe:0','-an','-c:v',cfg['output_codec'],
             '-crf',str(cfg['output_crf']),'-pix_fmt','yuv420p','-fps_mode','passthrough',
             '-movflags','+faststart',str(temporary)]
    cap=cv2.VideoCapture(row['input_path']); proc=None
    try:
        if not cap.isOpened(): raise IOError('Cannot open original video')
        if abs(cap.get(cv2.CAP_PROP_FPS)-float(row['fps']))>cfg['fps_tolerance']:
            raise IOError('Input FPS differs from frozen manifest')
        with log.open('wb') as errors:
            proc=subprocess.Popen(command,stdin=subprocess.PIPE,stderr=errors,stdout=subprocess.DEVNULL)
            count,sid=0,0
            while True:
                ok,frame=cap.read()
                if not ok: break
                if count>=int(row['frame_count']): raise IOError('Input has more frames than frozen manifest')
                if frame.shape[:2]!=(int(row['height']),int(row['width'])): raise IOError('Input dimensions changed')
                while count>=metadata['segments'][sid]['end_frame_exclusive']: sid+=1
                transformed=transform_frame(frame,masks[sid],metadata['crop'],cfg['output_size'])
                proc.stdin.write(transformed.tobytes()); count+=1
            proc.stdin.close()
            if proc.wait()!=0: raise IOError('FFmpeg encoder failed; see '+str(log))
            if count!=int(row['frame_count']): raise IOError('Input decode ended early')
        verified=verify_video(temporary,row,cfg)
        with temporary.open('rb') as stream: os.fsync(stream.fileno())
        os.replace(temporary,target)
        return verified
    finally:
        cap.release()
        if proc is not None and proc.poll() is None:
            proc.kill(); proc.wait()
        if temporary.exists(): temporary.unlink()
