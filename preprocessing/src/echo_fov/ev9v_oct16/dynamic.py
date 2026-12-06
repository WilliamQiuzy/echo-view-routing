"""Reuse V2 temporal range (>12), morphology, normalization and support."""
import cv2
import numpy as np
from echo_fov.fastsam_geometry import dynamic_prior, static_interface_mask


def evidence(frames):
    dynamic, support, coarse, parameters = dynamic_prior(frames)
    return dict(dynamic=dynamic, support=support, coarse=coarse,
                parameters=parameters, ui=static_interface_mask(frames),
                peak=np.max([cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in frames],axis=0))


def sample_frames(row):
    import json
    indices = json.loads(row['sampled_frame_indices'])
    frames = []
    cap = cv2.VideoCapture(row['input_path'])
    try:
        if not cap.isOpened():
            raise IOError('Cannot open input')
        for index in indices:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                raise IOError(f'Cannot seek sample {index}')
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != (int(row['height']),int(row['width'])):
                raise IOError(f'Cannot decode sample {index} at native dimensions')
            if abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-(index+1)) > .5:
                raise IOError('Decoder did not honor frozen sample index')
            frames.append(frame)
    finally:
        cap.release()
    return indices, frames
