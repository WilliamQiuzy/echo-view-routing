"""V2 named UI prompts, with positives restricted to eroded dynamic support."""
import cv2
import numpy as np
from echo_fov import fastsam_geometry as v2


def make_prompts(support, prior, frame, ui, cfg):
    band = cfg['boundary_refinement_width']
    result = v2.make_prompts(prior, frame, band, ui & ~v2.dilate(prior,band+1))
    core = v2.erode(support, cfg['positive_erosion_pixels'])
    ys,xs = np.nonzero(core)
    points = []
    if len(xs):
        # Farthest-point sampling distributes locations, not motion maxima.
        coords = np.column_stack((xs,ys))
        chosen = int(np.argmin(np.sum((coords-coords.mean(axis=0))**2,axis=1)))
        distances = np.full(len(coords),np.inf)
        for _ in range(min(cfg['positive_point_count'], len(coords))):
            p = coords[chosen]
            points.append(p.tolist())
            distances = np.minimum(distances, np.sum((coords-p)**2,axis=1))
            chosen = int(np.argmax(distances))
    outside = ~v2.dilate(prior,band+1)
    h,w = support.shape
    negatives = result['negative_points']
    for x,y in [(0,0),(w-1,0),(0,h-1),(w-1,h-1),(w//2,0),(w//2,h-1)]:
        if outside[y,x]:
            negatives.insert(0,[x,y])
    negatives = [list(p) for p in dict.fromkeys(map(tuple,negatives))][:cfg['negative_point_count']]
    y,x = np.nonzero(support)
    expand = cfg['loose_box_margin']
    dx,dy = max(4,int((x.max()-x.min()+1)*expand)),max(4,int((y.max()-y.min()+1)*expand))
    py,px = np.nonzero(prior)
    box = [max(0,min(int(x.min())-dx,int(px.min()))),max(0,min(int(y.min())-dy,int(py.min()))),
           min(w,max(int(x.max()+1)+dx,int(px.max()+1))),min(h,max(int(y.max()+1)+dy,int(py.max()+1)))]
    return dict(bboxes=[box],points=points+negatives,labels=[1]*len(points)+[0]*len(negatives),
                positive_points=points,negative_points=negatives)


def ui_rois(frames, prior, cfg):
    gray = np.stack([cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in frames])
    visible = np.percentile(gray,20,axis=0)>10
    h,w = prior.shape
    rois = {}
    for name, boxes in cfg['ui_regions'].items():
        m = np.zeros_like(prior)
        for x0,y0,x1,y1 in boxes:
            m[int(y0*h):int(y1*h),int(x0*w):int(x1*w)] = True
        rois[name] = m & visible & ~v2.erode(prior,cfg['boundary_refinement_width'])
    rois['interface'] = np.logical_or.reduce(list(rois.values()))
    return rois
