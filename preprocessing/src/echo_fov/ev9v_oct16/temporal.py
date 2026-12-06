"""V2 persistent-layout detection and extended Viterbi transition costs."""
import numpy as np
from echo_fov import fastsam_geometry as v2


def stable_segments(frames, cfg):
    local = []
    radius = cfg['layout_window_radius']
    for i in range(len(frames)):
        try:
            _,support,_,_ = v2.dynamic_prior(frames[max(0,i-radius):i+radius+1])
            local.append(v2.fit_fan_geometry(support,seed=cfg['seed'])[0])
        except ValueError:
            local.append(np.zeros(frames[0].shape[:2],bool))
    boundaries = [0]
    threshold = cfg['layout_iou']
    for i in range(2,len(local)-1):
        if (local[i-1].any() and local[i].any() and local[i+1].any()
            and v2.overlap(local[i-1],local[i])<threshold
            and v2.overlap(local[i],local[i+1])>=threshold
            and v2.overlap(local[boundaries[-1]],local[i])<threshold):
            boundaries.append(i)
    return list(zip(boundaries,boundaries[1:]+[len(frames)]))


def select_path(sets, prior, cfg):
    w = cfg['temporal_weights']
    if not any(w[k] for k in ('area_change','geometry_change','boundary_change')):
        return v2.temporal_path(sets,prior,w['iou'])
    # Same V2 DP/backtracking, augmented transition costs. Invalid masks never enter sets.
    nonempty = [i for i,s in enumerate(sets) if s]
    selected = [None]*len(sets)
    scores,backs = [],[]
    for t,fi in enumerate(nonempty):
        unary = np.array([a['score'] for a,_ in sets[fi]])
        if not t:
            scores.append(unary); backs.append(None)
            continue
        transitions = np.zeros((len(sets[nonempty[t-1]]),len(sets[fi])))
        for a,(ia,ma) in enumerate(sets[nonempty[t-1]]):
            ba = ma ^ v2.erode(ma,1)
            for b,(ib,mb) in enumerate(sets[fi]):
                bb = mb ^ v2.erode(mb,1)
                transitions[a,b] = (w['iou']*v2.overlap(ma,mb)
                    - w['area_change']*abs(np.log(max(1,ma.sum())/max(1,mb.sum())))
                    - w['geometry_change']*abs(ia['coarse_geometry_agreement']-ib['coarse_geometry_agreement'])
                    - w['boundary_change']*(1-v2.overlap(v2.dilate(ba,2),v2.dilate(bb,2))))
        totals = scores[-1][:,None]+transitions
        backs.append(totals.argmax(axis=0)); scores.append(unary+totals.max(axis=0))
    if nonempty:
        best = int(scores[-1].argmax())
        for t in range(len(nonempty)-1,-1,-1):
            selected[nonempty[t]] = sets[nonempty[t]][best]
            if t: best = int(backs[t][best])
    return selected
