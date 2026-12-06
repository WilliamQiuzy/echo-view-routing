"""Geometry-based field priors and constrained FastSAM boundary refinement.

The existing dynamic-pixel mask supplies coarse support only. Geometry fills
interior dark/stationary areas. FastSAM cannot remove the protected interior or
add pixels beyond a narrow boundary band. No detector confidence enters scoring.
"""
import warnings

import cv2
import numpy as np
from skimage.measure import CircleModel, LineModelND, ransac

from echo_fov.dynamic_pixels import build_dynamic_mask, largest_component, fill_holes


def overlap(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def dilate(mask, pixels):
    return cv2.dilate(mask.astype('uint8'), cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2*pixels+1, 2*pixels+1))).astype(bool)


def erode(mask, pixels):
    return cv2.erode(mask.astype('uint8'), cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2*pixels+1, 2*pixels+1)),
        borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def dynamic_prior(frames):
    gray = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames])
    coarse, summary, stages = build_dynamic_mask(gray)
    if coarse is None:
        raise ValueError('No dynamic support; cannot establish a reliable fan geometry')
    motion = stages['temporal_motion_map']
    dynamic = np.clip(motion / max(1., float(np.percentile(motion[coarse], 95))), 0, 1)
    # Remove thin connected ECG/depth branches before fitting, retaining the
    # original method and original coarse mask for independent diagnostics.
    k = max(3, int(round(min(coarse.shape)*.025)) | 1)
    support = cv2.morphologyEx(coarse.astype('uint8'), cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    support = fill_holes(largest_component(support.astype(bool)))
    return dynamic, support, coarse, summary


def static_interface_mask(frames):
    """Identify long, stationary vertical UI marks at the far-right margin.

    This does not blanket-remove a margin or stationary fan tissue: a positive
    line must persist at the same pixels, be narrow, and span >=18% of height.
    """
    gray=np.stack([cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in frames])
    h,w=gray.shape[1:]
    persistent=np.percentile(gray,10,axis=0)>8
    median=np.median(gray,axis=0)
    # UI strokes may change brightness with gain/video compression while their
    # location remains fixed. Permit persistent narrow ridges as well as pixels
    # with low intensity variation; broad stationary tissue is not a ridge.
    ridge=median-(np.roll(median,3,axis=1)+np.roll(median,-3,axis=1))/2
    stationary=persistent & ((np.ptp(gray.astype(float),axis=0)<12)|(ridge>12))
    stationary[:,:int(.88*w)]=False
    vertical=cv2.morphologyEx(stationary.astype('uint8'),cv2.MORPH_OPEN,
                             np.ones((max(9,int(h*.18)),1),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(vertical,8)
    selected=np.zeros((h,w),bool)
    for label in range(1,n):
        x,y,bw,bh,area=stats[label]
        if bw<=max(3,int(w*.045)) and bh>=h*.18:
            selected|=labels==label
    return dilate(selected,2)


def robust_line(points, seed):
    if len(points) < 6:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model, inliers = ransac(np.asarray(points, float), LineModelND,
            min_samples=2, residual_threshold=2., max_trials=300, rng=np.random.default_rng(seed))
    if model is None or inliers is None or inliers.sum() < 6:
        return None
    origin, direction = model.origin, model.direction
    if abs(direction[1]) < .1:
        return None
    slope = float(direction[0]/direction[1])
    return slope, float(origin[0]-slope*origin[1]), float(inliers.mean())


def fit_fan_geometry(support, seed=325, peak=None):
    """Fit and compare explicit sector/truncated-sector/trapezoid/rectangle.

    Sector sides are RANSAC lines and the distal arc is a RANSAC circle, with
    center/apex and radius validation. Truncation may be a proximal flat plane
    or an image-edge crop. Unsupported fits fall back to a flagged rectangle.
    """
    support = np.asarray(support, bool)
    h, w = support.shape
    ys, xs = np.nonzero(support)
    if len(xs) < max(25, h*w*.01):
        raise ValueError('Insufficient dynamic support for fan geometry')
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    yy, xx = np.mgrid[:h, :w]
    bh = y1-y0+1
    left, right = [], []
    for y in range(y0+max(2, int(bh*.06)), y0+int(bh*.65)):
        x = np.flatnonzero(support[y])
        if len(x) > 4:
            if x[0] > 1:
                left.append((x[0], y))
            if x[-1] < w-2:
                right.append((x[-1], y))
    lm, rm = robust_line(left, seed), robust_line(right, seed+1)
    hypotheses = []

    def add(name, mask, params, fit_support):
        area = int(mask.sum())
        if not area or mask.mean() > .9:
            return
        coverage = float((mask & support).sum()/support.sum())
        excess = float((mask & ~support).sum()/area)
        # Under-coverage is more costly than filling the dark fan interior.
        score = coverage - .35*excess + .04*fit_support
        hypotheses.append(dict(family=name, mask=mask, parameters=params, support_coverage=coverage,
                               excess_fraction=excess, fit_support=fit_support, score=score))

    rectangle = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
    add('rectangle', rectangle, dict(x0=x0, x1=x1, y0=y0, y1=y1), .5)
    if lm and rm and lm[0] < rm[0]:
        ls, li, lf = lm
        rs, ri, rf = rm
        top_width = (rs-ls)*y0+ri-li
        bottom_width = (rs-ls)*y1+ri-li
        if bottom_width > 5 and top_width >= -10:
            wedge = (xx >= ls*yy+li-1) & (xx <= rs*yy+ri+1)
            trap = wedge & (yy >= y0) & (yy <= y1)
            add('trapezoid', trap, dict(left=[ls,li], right=[rs,ri], top=y0, bottom=y1), min(lf,rf))
            apex_y = (li-ri)/(rs-ls)
            apex_x = ls*apex_y+li
            lower = []
            for x in range(x0+2, x1-1):
                ys_col = np.flatnonzero(support[:,x])
                if len(ys_col) and y0+.65*bh <= ys_col[-1] < h-2:
                    lower.append((x, ys_col[-1]))
            if len(lower) >= 12 and -.5*h <= apex_y < y0+.15*bh and 0 <= apex_x < w:
                # A true circular sector also admits a circle centered on the
                # side-line intersection. This constrained fit is less prone
                # to enormous radii from a short, nearly flat distal arc.
                radial = np.hypot(np.array(lower)[:,0]-apex_x,np.array(lower)[:,1]-apex_y)
                radial_radius = float(np.median(radial))
                radial_fraction = float((abs(radial-radial_radius)<3).mean())
                proximal = y0 if y0-apex_y > max(6,.07*bh) else max(0,apex_y)
                if peak is not None and proximal==y0:
                    visible = (peak>8) & wedge & (yy>=max(0,apex_y)) & (yy<y0)
                    if np.count_nonzero(visible.sum(axis=1)>=4)>=3:
                        proximal=max(0,apex_y)
                if radial_fraction>=.45:
                    radial_sector=wedge & ((xx-apex_x)**2+(yy-apex_y)**2 <= (radial_radius+1)**2) & (yy>=proximal)
                    family='truncated_sector' if proximal>apex_y+6 or x0<=1 or x1>=w-2 or y1>=h-2 else 'sector'
                    add(family,radial_sector,dict(left=[ls,li],right=[rs,ri],apex=[apex_x,apex_y],
                        center=[apex_x,apex_y],radius=radial_radius,proximal=proximal,
                        fit='apex_constrained_circle'),min(lf,rf,radial_fraction))
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    circle, inliers = ransac(np.asarray(lower,float), CircleModel, min_samples=3,
                        residual_threshold=2., max_trials=400, rng=np.random.default_rng(seed+2))
                if circle is not None and inliers is not None:
                    cx, cy = map(float,circle.center)
                    radius = float(circle.radius)
                    # Reject a spurious, almost-flat circle or a circle fitted
                    # to an anatomy cavity instead of the distal field border.
                    valid = (bh*.5 < radius < np.hypot(h,w)*1.5 and inliers.mean() >= .35
                             and np.hypot(cx-apex_x,cy-apex_y) < radius*.28)
                    if valid:
                        truncated = proximal>apex_y+6
                        sector = wedge & ((xx-cx)**2+(yy-cy)**2 <= (radius+1)**2) & (yy >= proximal)
                        family = 'truncated_sector' if truncated or x0 <= 1 or x1 >= w-2 or y1 >= h-2 else 'sector'
                        add(family, sector, dict(left=[ls,li], right=[rs,ri], apex=[apex_x,apex_y],
                            center=[cx,cy], radius=radius, proximal=proximal), min(lf,rf,float(inliers.mean())))
    if not hypotheses:
        raise ValueError('No plausible geometric hypothesis')
    best = max(hypotheses, key=lambda d:d['score'])
    # Prefer a supported curved field over a flat-ended approximation of it.
    sectors = [d for d in hypotheses if 'sector' in d['family'] and d['support_coverage'] >= .92]
    if sectors and max(sectors,key=lambda d:d['score'])['score'] >= best['score']-.025:
        best = max(sectors,key=lambda d:d['score'])
    geometry = best['mask']
    diag = {k:v for k,v in best.items() if k!='mask'}
    diag['hypotheses'] = [{k:v for k,v in d.items() if k!='mask'} for d in hypotheses]
    diag['review_required'] = bool(best['support_coverage'] < .94 or best['excess_fraction'] > .3 or best['fit_support'] < .45)
    return geometry, diag


def make_prompts(geometry, frame, band=3, ui_exclusion=None):
    h,w = geometry.shape
    y,x = np.nonzero(geometry)
    box = [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]
    core = erode(geometry, max(2,band))
    points = []
    for yf in [.2,.4,.6,.8]:
        row = int(y.min()+yf*(y.max()-y.min()))
        columns = np.flatnonzero(core[row])
        if len(columns):
            for xf in [.25,.5,.75]:
                points.append([int(columns[int(xf*(len(columns)-1))]),row])
    outside = ~dilate(geometry,band+1)
    negative = []
    # Named UI zones provide explicit prompts; only outside-geometry pixels
    # qualify, so a cropped fan is not blindly cut by hard-coded margins.
    zones = [(0,0,int(.15*w),h), (int(.88*w),0,w,h),
             (int(.6*w),0,w,int(.5*h)), (0,0,w,int(.13*h)), (0,int(.93*h),w,h)]
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    for x0,y0,x1,y1 in zones:
        eligible = outside[y0:y1,x0:x1].copy()
        for _ in range(4):
            if not eligible.any():
                break
            values = np.where(eligible,gray[y0:y1,x0:x1].astype(float)+1,-1)
            py,px = np.unravel_index(np.argmax(values),values.shape)
            negative.append([int(px+x0),int(py+y0)])
            cv2.circle(eligible.view('uint8'),(int(px),int(py)),max(5,band*2),0,-1)
    if ui_exclusion is not None and ui_exclusion.any():
        ys,xs=np.nonzero(ui_exclusion)
        for i in np.linspace(0,len(xs)-1,min(8,len(xs))).astype(int):
            negative.append([int(xs[i]),int(ys[i])])
    return dict(bboxes=[box], points=points+negative, labels=[1]*len(points)+[0]*len(negative),
                positive_points=points, negative_points=negative)


def score_candidate(mask,dynamic,geometry,prompts,previous,cfg):
    area = max(1,int(mask.sum()))
    band = int(cfg.get('boundary_band_px',3))
    outside = ~geometry
    far = ~dilate(geometry,band)
    positives,negatives = prompts['positive_points'],prompts['negative_points']
    point_fraction = lambda p: float(np.mean([mask[y,x] for x,y in p])) if p else 0.
    outside_fraction = float((mask & outside).sum()/area)
    far_fraction = float((mask & far).sum()/area)
    negative = point_fraction(negatives)
    ui = np.zeros_like(mask)
    for x,y in negatives:
        cv2.circle(ui.view('uint8'),(x,y),4,1,-1)
    ui &= outside
    leakage = float((mask & ui).sum()/max(1,ui.sum()))
    opening = cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))).astype(bool)
    appendage = float((mask & ~opening & outside).sum()/area)
    coverage = float(dynamic[mask & geometry].sum()/max(1,dynamic[geometry].sum()))
    agreement = overlap(mask,geometry)
    connected = float(largest_component(mask).sum()/area)
    temporal = overlap(mask,previous) if previous is not None else agreement
    ratio = float(mask.sum()/max(1,geometry.sum()))
    plausible = cfg.get('min_area',.08) <= mask.mean() <= cfg.get('max_area',.85) and .35 <= ratio <= 1.35
    score = (.23*coverage+.26*agreement+.18*point_fraction(positives)+.08*connected+.15*temporal+.10*float(plausible)
             -.5*negative-.5*leakage-.7*outside_fraction-.8*far_fraction-.8*appendage)
    reasons = []
    if not plausible:
        reasons.append('implausible_area')
    if far_fraction > cfg.get('max_far_outside_fraction',.025):
        reasons.append('distant_interface_or_outside_fan')
    if negative > .15:
        reasons.append('negative_prompt_hit')
    if score < cfg.get('candidate_threshold',.48):
        reasons.append('low_composite_score')
    return dict(score=float(score) if plausible else 0., area_ratio=float(mask.mean()), geometry_agreement=agreement,
        positive_point_coverage=point_fraction(positives),negative_point_penalty=negative,ui_leakage_penalty=leakage,
        outside_fan_penalty=outside_fraction,far_outside_fraction=far_fraction,thin_appendage_penalty=appendage,
        connectedness=connected,area_plausible=plausible,dynamic_coverage=coverage,temporal_iou=temporal,
        accepted=not reasons,rejection_reason=';'.join(reasons))


def temporal_path(candidate_sets, geometry, weight=.35):
    """Viterbi selection across a stable segment; absent candidates are explicit."""
    nonempty = [i for i,items in enumerate(candidate_sets) if items]
    selected = [None]*len(candidate_sets)
    if not nonempty:
        return selected
    scores,backs = [],[]
    for t,fi in enumerate(nonempty):
        items = candidate_sets[fi]
        unary = np.array([info['score'] for info,mask in items])
        if t==0:
            scores.append(unary)
            backs.append(None)
        else:
            previous = candidate_sets[nonempty[t-1]]
            transition = np.array([[overlap(m0,m1) for _,m1 in items] for _,m0 in previous])
            totals = scores[-1][:,None]+weight*transition
            backs.append(np.argmax(totals,axis=0))
            scores.append(unary+totals.max(axis=0))
    best = int(np.argmax(scores[-1]))
    for t in range(len(nonempty)-1,-1,-1):
        selected[nonempty[t]]=candidate_sets[nonempty[t]][best]
        if t:
            best=int(backs[t][best])
    return selected


def boundary_consensus(geometry,masks,dynamic,cfg,ui_exclusion=None):
    valid = [m for m in masks if m is not None and m.any()]
    probability = np.mean(valid,axis=0) if valid else geometry.astype(float)
    raw = probability >= cfg.get('consensus_threshold',.5)
    band = int(cfg.get('boundary_band_px',3))
    core,outer = erode(geometry,band),dilate(geometry,band)
    # Removal requires very consistent rejection plus almost no motion; only
    # boundary pixels can be removed. Low candidate count disables refinement.
    enough = len(valid)>=3
    remove = geometry & ~core & (probability < .1) & (dynamic < .04) if enough else np.zeros_like(geometry)
    add = outer & ~geometry & (probability > .8) & (dynamic > .15) if enough else np.zeros_like(geometry)
    final = (geometry & ~remove) | add
    final = fill_holes(largest_component(final)) | core
    final &= outer
    if ui_exclusion is not None:
        final &= ~ui_exclusion
    return raw, final, probability, dict(geometry_only_fallback=not enough,
        refined_pixels=int((final^geometry).sum()),protected_interior_pixels=int(core.sum()),
        rejected_frame_count=len(masks)-len(valid))
