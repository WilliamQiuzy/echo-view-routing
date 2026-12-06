"""One union-based square crop, in original pixel coordinates."""
import math
import cv2
import numpy as np


def plan_crop(masks, margin=.05, minimum=4):
    union = np.logical_or.reduce(masks)
    y, x = np.nonzero(union)
    if not len(x):
        raise ValueError('Cannot crop an empty mask')
    h, w = union.shape
    x0, x1, y0, y1 = int(x.min()), int(x.max()+1), int(y.min()), int(y.max()+1)
    bw, bh = x1-x0, y1-y0
    size = math.ceil(max(bw+2*max(minimum, margin*bw), bh+2*max(minimum, margin*bh)))
    cx, cy = (x0+x1)/2, (y0+y1)/2
    left, top = math.floor(cx-size/2), math.floor(cy-size/2)
    right, bottom = left+size, top+size
    return dict(mask_bbox=[x0,y0,x1,y1], crop_center_x=cx, crop_center_y=cy,
                crop_size_original_pixels=size, crop_left=left, crop_top=top,
                crop_right=right, crop_bottom=bottom, pad_left=max(0,-left),
                pad_top=max(0,-top), pad_right=max(0,right-w), pad_bottom=max(0,bottom-h))


def validate_crop(plan, shape):
    h,w = shape
    size = int(plan['crop_size_original_pixels'])
    l,t,r,b = (int(plan['crop_'+k]) for k in ('left','top','right','bottom'))
    if size <= 0 or r-l != size or b-t != size or min(r,w)<=max(l,0) or min(b,h)<=max(t,0):
        raise ValueError('Invalid square crop')
    expected = dict(pad_left=max(0,-l), pad_top=max(0,-t), pad_right=max(0,r-w), pad_bottom=max(0,b-h))
    if any(int(plan[k]) != v for k,v in expected.items()):
        raise ValueError('Crop padding mismatch')


def transform_frame(frame, mask, plan, size=224):
    validate_crop(plan, frame.shape[:2])
    if mask.shape != frame.shape[:2] or not mask.any():
        raise ValueError('Invalid native mask')
    h,w = mask.shape
    l,t,r,b = (int(plan['crop_'+k]) for k in ('left','top','right','bottom'))
    n = int(plan['crop_size_original_pixels'])
    square = np.zeros((n,n,3), np.uint8)
    x0,x1,y0,y1 = max(0,l),min(w,r),max(0,t),min(h,b)
    square[y0-t:y1-t,x0-l:x1-l] = frame[y0:y1,x0:x1] * mask[y0:y1,x0:x1,None]
    return cv2.resize(square, (size,size), interpolation=cv2.INTER_AREA if n>size else cv2.INTER_LINEAR)
