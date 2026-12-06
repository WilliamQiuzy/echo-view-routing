"""Observed ultrasound-field boundaries, without idealized geometry templates.

Coordinates are measured independently per frame and from robust aggregated
evidence, then reduced by temporal median. Missing evidence never triggers a
sector/rectangle fallback. FastSAM can supply small, agreeing boundary updates.
"""
import warnings

import cv2
import numpy as np
from scipy.signal import savgol_filter
from scipy.ndimage import median_filter

from echo_fov.dynamic_pixels import largest_component, fill_holes
from echo_fov.fastsam_geometry import dilate, erode, static_interface_mask, score_candidate

ALGORITHM_VERSION = 'evidence_boundaries_v3'
BOUNDARIES = ('left', 'right', 'bottom')


def _normalize(values, floor=0.):
    values = np.maximum(values.astype(np.float32)-floor, 0)
    positive = values[values > 0]
    scale = max(float(np.percentile(positive, 95)), 1.) if positive.size else 1.
    return np.clip(values/scale, 0, 1)


def _static_content(gray, intensity_scale, texture_scale=None, gradient_scale=None):
    gray = gray.astype(np.float32)
    mean = cv2.blur(gray, (5, 5))
    texture = np.sqrt(np.maximum(cv2.blur(gray*gray, (5, 5))-mean*mean, 0))
    gradient = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
                             cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))/8
    intensity = np.sqrt(np.clip((gray-1.5)/intensity_scale, 0, 1))
    texture_norm = _normalize(texture, .5) if texture_scale is None else np.clip(texture/texture_scale, 0, 1)
    gradient_norm = _normalize(gradient, .5) if gradient_scale is None else np.clip(gradient/gradient_scale, 0, 1)
    # Intensity gating prevents gradients/texture windows spilling into pure
    # black background. Enclosed dark holes are retained by boundary filling.
    content = (.55*intensity+.30*texture_norm+.15*gradient_norm)*(gray > 1.5)
    return content, texture, gradient


def _threshold(evidence, cfg):
    # A bounded robust estimate from low-valued pixels avoids bright anatomy
    # setting the threshold for dark but textured stationary field edges.
    values = evidence[evidence > 0]
    if not len(values):
        return float(cfg.get('evidence_floor', .04))
    lower = values[values <= np.quantile(values, .25)]
    median = float(np.median(lower))
    mad = float(np.median(abs(lower-median)))
    return max(float(cfg.get('evidence_floor', .04)), min(.10, median*.2+mad))


def evidence_support(evidence, exclusion, cfg):
    binary = ((evidence > _threshold(evidence, cfg)) & ~exclusion).astype('uint8')
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    # Crop-touching evidence is retained; there is no margin/sector clip here.
    return largest_component(binary.astype(bool) & ~exclusion)


def interface_exclusion(frames, combined, gray, cfg):
    """Retain the v2 depth-line detector and named EV9V interface zones.

    Persistent text/UI components separated from the principal field are
    excluded. Zones identify likely UI, not unconditional crop rectangles.
    """
    exclusion = static_interface_mask(frames)
    seed = evidence_support(combined, exclusion, cfg)
    h, w = combined.shape
    zones = np.zeros((h, w), bool)
    zones[:, :int(.15*w)] = True             # left text
    zones[:, int(.88*w):] = True             # right scale
    zones[:int(.5*h), int(.60*w):] = True    # upper-right UI
    zones[:int(.13*h)] = True               # header
    zones[int(.93*h):] = True               # ECG/footer
    persistent = np.percentile(gray, 20, axis=0) > 3
    detached = persistent & zones & ~dilate(fill_holes(seed), 3)
    exclusion |= dilate(detached, 1)
    return exclusion


def build_evidence(frames, cfg=None):
    cfg = cfg or {}
    gray = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]).astype(np.float32)
    if len(gray) < 1:
        raise ValueError('No sampled frames')
    differences = abs(np.diff(gray, axis=0))
    dynamic_raw = np.median(differences, axis=0) if len(differences) else np.zeros(gray.shape[1:], np.float32)
    dynamic = _normalize(dynamic_raw, cfg.get('dynamic_noise_floor', 1.))
    median_intensity = np.median(gray, axis=0)
    positive = median_intensity[median_intensity > 1.5]
    intensity_scale = max(8., float(np.percentile(positive, 95))) if positive.size else 8.
    static, texture, gradient = _static_content(median_intensity, intensity_scale)
    combined = 1-(1-dynamic)*(1-static)
    exclusion = interface_exclusion(frames, combined, gray, cfg)
    dynamic[exclusion] = static[exclusion] = combined[exclusion] = 0
    per_frame = []
    for i, frame in enumerate(gray):
        local_diff = differences[max(0, i-1):min(len(differences), i+1)]
        local = _normalize(np.median(local_diff, axis=0), cfg.get('dynamic_noise_floor', 1.)) if len(local_diff) else np.zeros_like(frame)
        content, _, _ = _static_content(frame, intensity_scale)
        evidence = 1-(1-local)*(1-content)
        evidence[exclusion] = 0
        per_frame.append(evidence)
    return dict(dynamic=dynamic, dynamic_raw=dynamic_raw, static=static, combined=combined,
                median_intensity=median_intensity, texture=texture, gradient=gradient,
                exclusion=exclusion, per_frame=per_frame)


def boundary_points(support, min_span=3):
    h, w = support.shape
    left, right, bottom = np.full(h, np.nan), np.full(h, np.nan), np.full(w, np.nan)
    for y in range(h):
        xs = np.flatnonzero(support[y])
        if len(xs) >= min_span:
            left[y], right[y] = xs[0], xs[-1]
    for x in range(w):
        ys = np.flatnonzero(support[:, x])
        if len(ys) >= min_span:
            bottom[x] = ys[-1]
    return dict(left=left, right=right, bottom=bottom)


def _fill_short_gaps(values, max_gap):
    result = values.copy()
    valid = np.flatnonzero(np.isfinite(values))
    for a, b in zip(valid[:-1], valid[1:]):
        if 1 < b-a <= max_gap+1:
            result[a:b+1] = np.linspace(values[a], values[b], b-a+1)
    return result


def _local_robust_line(values, window):
    """Local linear IRLS, not a global straight-side assumption."""
    result = values.copy()
    for i in range(len(values)):
        lo, hi = max(0, i-window//2), min(len(values), i+window//2+1)
        x = np.arange(lo, hi)-i
        y = values[lo:hi]
        design = np.column_stack([np.ones(len(x)), x])
        spatial = (1-(abs(x)/(max(1, window//2)+1))**3)**3
        weights = spatial.copy()
        for _ in range(3):
            root = np.sqrt(weights)
            coeff = np.linalg.lstsq(design*root[:, None], y*root, rcond=None)[0]
            residual = y-design@coeff
            scale = max(.5, 1.4826*np.median(abs(residual-np.median(residual))))
            weights = spatial*np.minimum(1, 1.5*scale/np.maximum(abs(residual), 1e-6))
        result[i] = coeff[0]
    return result


def smooth_boundary(values, kind, cfg):
    values = _fill_short_gaps(values, int(cfg.get('boundary_max_gap', 3)))
    result = values.copy()
    valid = np.flatnonzero(np.isfinite(values))
    runs = np.split(valid, np.flatnonzero(np.diff(valid) > 1)+1)
    for indices in runs:
        if len(indices) < 3:
            continue
        data = values[indices]
        local_median = median_filter(data, size=5, mode='nearest')
        residual = abs(data-local_median)
        mad = median_filter(residual, size=5, mode='nearest')
        # Despike only isolated outliers; real steps/crops survive the median.
        clean = np.where(residual > np.maximum(3., 4*mad), local_median, data)
        if kind == 'bottom':
            window = min(int(cfg.get('distal_smoothing_window', 9)) | 1, len(data)//2*2-1)
            smoothed = savgol_filter(clean, window, min(2, window-1)) if window >= 3 else clean
        else:
            smoothed = _local_robust_line(clean, int(cfg.get('side_smoothing_window', 11)) | 1)
        shift = float(cfg.get('boundary_max_smoothing_shift', 1.5))
        result[indices] = np.clip(smoothed, clean-shift, clean+shift)
        # Exact image-edge coordinates are observations, not extrapolations.
        result[indices[data == 0]] = 0
    return result


def rasterize(boundaries, shape, exclusion):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    mask = ((xx >= np.rint(boundaries['left'])[:, None]) &
            (xx <= np.rint(boundaries['right'])[:, None]) &
            (yy <= np.rint(boundaries['bottom'])[None, :]))
    return largest_component(mask & ~exclusion)


def estimate_boundaries(frames, cfg=None, evidence=None):
    cfg = cfg or {}
    evidence = build_evidence(frames, cfg) if evidence is None else evidence
    exclusion = evidence['exclusion']
    support = evidence_support(evidence['combined'], exclusion, cfg)
    if support.sum() < max(16, support.size*.005):
        raise ValueError('No usable ultrasound-field evidence; no geometry fallback')
    raw = [boundary_points(evidence_support(e, exclusion, cfg)) for e in evidence['per_frame']]
    aggregated = boundary_points(support)
    median, spread, smooth = {}, {}, {}
    for name in BOUNDARIES:
        values = np.stack([r[name] for r in raw])
        count = np.isfinite(values).sum(axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            mid = np.nanmedian(values, axis=0)
            mad = np.nanmedian(abs(values-mid), axis=0)
        # Sparse outlier-only edges cannot create a field. The aggregated map
        # contributes an observation only where temporal support also exists.
        mid[count < max(1, int(np.ceil(len(raw)*.5)))] = np.nan
        # Large disagreement is a review flag; never replace observations with
        # a sector/trapezoid or average complete binary masks.
        median[name], spread[name] = mid, mad
        smooth[name] = smooth_boundary(mid, name, cfg)
    mask = rasterize(smooth, support.shape, exclusion)
    if not mask.any():
        raise ValueError('Insufficient supported boundaries; no geometry fallback')
    disagreements = [abs(median[k]-aggregated[k]) for k in BOUNDARIES]
    finite = np.concatenate([v[np.isfinite(v)] for v in disagreements])
    info = dict(method='independent_temporal_median_boundaries', geometry_fallback=False,
                evidence_coverage=float(evidence['combined'][mask].sum()/max(1, evidence['combined'].sum())),
                median_aggregate_disagreement=float(np.median(finite)) if len(finite) else None,
                review_required=not len(finite) or bool(np.quantile(finite, .9) > 5),
                fastsam_adjusted_points=0, fastsam_used=False)
    return dict(evidence=evidence, support=support, raw=raw, aggregated=aggregated,
                median=median, spread=spread, smoothed=smooth, mask=mask, info=info)


def score_boundary_candidate(mask, evidence, field, prompts, previous, cfg):
    info = score_candidate(mask, evidence, field, prompts, previous, cfg)
    edge = mask & ~erode(mask, 1)
    observed_edge = field & ~erode(field, 1)
    agreement = float((edge & dilate(observed_edge, 2)).sum()/max(1, edge.sum()))
    info['image_field_agreement'] = info.pop('geometry_agreement')
    info['boundary_evidence_agreement'] = agreement
    info['score'] = .65*info['score']+.35*agreement
    if agreement < cfg.get('fastsam_min_boundary_agreement', .35):
        info['accepted'] = False
        info['rejection_reason'] += ';boundary_disagrees_with_image_evidence'
    return info


def optional_fastsam_refinement(result, masks, cfg):
    """Small coordinate updates only at agreeing image-supported edges."""
    valid = [boundary_points(m) for m in masks if m is not None and m.any()]
    curves = {k:v.copy() for k,v in result['smoothed'].items()}
    adjusted = 0
    if valid:
        combined = result['evidence']['combined']
        for name in BOUNDARIES:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                candidate = np.nanmedian(np.stack([m[name] for m in valid]), axis=0)
            base = curves[name]
            for i in np.flatnonzero(np.isfinite(base) & np.isfinite(candidate) & (abs(candidate-base) <= 2)):
                coordinate = int(round(candidate[i]))
                y, x = (coordinate, i) if name == 'bottom' else (i, coordinate)
                if combined[y, x] <= _threshold(combined, cfg):
                    continue
                update = float(cfg.get('fastsam_boundary_weight', .25))*(candidate[i]-base[i])
                if abs(update) > 1e-6:
                    base[i] += np.clip(update, -.5, .5)
                    adjusted += 1
    final = rasterize(curves, result['mask'].shape, result['evidence']['exclusion'])
    info = dict(result['info'], fastsam_used=adjusted > 0, fastsam_adjusted_points=adjusted,
                no_valid_fastsam_candidate=not bool(valid))
    return final, curves, info
