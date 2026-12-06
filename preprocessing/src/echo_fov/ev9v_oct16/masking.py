"""Frozen V2 protected-interior consensus and conservative failure envelope."""
import cv2
import numpy as np
from echo_fov import fastsam_geometry as v2
from .config import v2_config


def dynamic_envelope(support, ui):
    if not support.any():
        raise ValueError('No reliable dynamic evidence; full-frame fallback forbidden')
    y,x = np.nonzero(support)
    hull = cv2.convexHull(np.column_stack((x,y)).astype('int32'))
    mask = np.zeros(support.shape,np.uint8)
    cv2.fillConvexPoly(mask,hull,1)
    return mask.astype(bool) & ~ui


def final_mask(prior, selected, evidence, cfg):
    _,final,probability,info = v2.boundary_consensus(prior,selected,evidence['dynamic'],
                                                    v2_config(cfg),evidence['ui'])
    if not final.any() or final.all():
        raise ValueError('Empty or full-frame final mask is forbidden')
    return final,probability,info
