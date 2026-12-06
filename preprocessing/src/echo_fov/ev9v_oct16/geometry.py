"""Reconstruct and compare the hypotheses produced by the frozen V2 fitter."""
import numpy as np
from echo_fov import fastsam_geometry as v2


def rasterize(family, p, shape):
    yy,xx = np.mgrid[:shape[0],:shape[1]]
    if family == 'rectangle':
        return (xx>=p['x0']) & (xx<=p['x1']) & (yy>=p['y0']) & (yy<=p['y1'])
    left,right = p['left'],p['right']
    wedge = (xx>=left[0]*yy+left[1]-1) & (xx<=right[0]*yy+right[1]+1)
    if family == 'trapezoid':
        return wedge & (yy>=p['top']) & (yy<=p['bottom'])
    cx,cy = p['center']
    return wedge & ((xx-cx)**2+(yy-cy)**2<=(p['radius']+1)**2) & (yy>=p['proximal'])


def classify(family, mask, cfg):
    if family == 'rectangle':
        y,x = np.nonzero(mask)
        ratio = (int(x.max())-int(x.min())+1)/(int(y.max())-int(y.min())+1)
        if cfg['square_aspect_ratio'][0] <= ratio <= cfg['square_aspect_ratio'][1]:
            return 'square'
    return family


def choose_geometry(evidence, selected, cfg):
    support = evidence['support']
    base,fit = v2.fit_fan_geometry(support,seed=cfg['seed'],peak=evidence['peak'])
    valid = [m for m in selected if m is not None and m.any()]
    hypotheses = []
    sy = np.flatnonzero(support.any(axis=1))
    sx = np.flatnonzero(support.any(axis=0))
    for record in fit['hypotheses']:
        record = dict(record)
        mask = rasterize(record['family'],record['parameters'],support.shape)
        area = max(1,int(mask.sum()))
        lateral,distal = [],[]
        for y in sy:
            a,b = np.flatnonzero(support[y]),np.flatnonzero(mask[y])
            if len(b): lateral.extend([abs(int(a[0])-int(b[0])),abs(int(a[-1])-int(b[-1]))])
            else: lateral.append(support.shape[1])
        for x in sx:
            a,b = np.flatnonzero(support[:,x]),np.flatnonzero(mask[:,x])
            distal.append(abs(int(a[-1])-int(b[-1])) if len(b) else support.shape[0])
        metrics = dict(dynamic_support_coverage=float((mask & support).sum()/max(1,support.sum())),
            FastSAM_mask_agreement=float(np.mean([v2.overlap(mask,m) for m in valid])) if valid else 0.,
            lateral_boundary_residual=float(np.mean(lateral)/support.shape[1]),
            distal_boundary_residual=float(np.mean(distal)/support.shape[0]),
            temporal_consistency=float(1-np.std([v2.overlap(mask,m) for m in valid])) if valid else 0.,
            UI_overlap=float((mask & evidence['ui']).sum()/area),
            outside_prior_leakage=float((mask & ~v2.dilate(base,cfg['boundary_refinement_width'])).sum()/area),
            area_plausibility=float(cfg['candidate_hard_gates']['min_area']<=mask.mean()<=cfg['candidate_hard_gates']['max_area']),
            v2_geometry_score=record['score'])
        score = sum(metrics[k]*v for k,v in cfg['geometry_weights'].items())
        record.update(metrics,total_penalized_geometry_score=float(score),score=float(score))
        hypotheses.append((record,mask))
    # Compare families, not two alternative circle fits from the same family.
    by_family = {}
    for r,m in hypotheses:
        if r['family'] not in by_family or r['score']>by_family[r['family']][0]['score']:
            by_family[r['family']] = (r,m)
    ordered = sorted(by_family.values(),key=lambda p:p[0]['score'],reverse=True)
    best,mask = ordered[0]
    second = ordered[1][0] if len(ordered)>1 else None
    info = dict(best, selected_geometry=classify(best['family'],mask,cfg),
        second_best_geometry=second['family'] if second else 'unknown',
        second_best_score=second['score'] if second else None,
        geometry_score_margin=best['score']-second['score'] if second else None,
        family_scores={f:by_family[f][0] if f in by_family else {'score':None,'reason':'unsupported_by_v2_fit'}
                       for f in ('sector','truncated_sector','trapezoid','rectangle')},
        hypotheses=[r for r,_ in hypotheses],v2_selected_family=fit['family'])
    return mask,info


def review_reasons(info, fallback, no_candidates, cfg):
    kind = info['selected_geometry']
    reasons = [kind.upper()] if kind in {'trapezoid','rectangle','square'} else []
    if kind == 'unknown' or info['score']<cfg['geometry_confidence_threshold']:
        reasons.append('LOW_GEOMETRY_CONFIDENCE')
    margin = info['geometry_score_margin']
    if margin is None or margin<cfg['geometry_margin_threshold']:
        reasons.append('AMBIGUOUS_GEOMETRY')
    if fallback: reasons.append(fallback.upper())
    if no_candidates: reasons.append('NO_RELIABLE_FASTSAM_MASK')
    return reasons
