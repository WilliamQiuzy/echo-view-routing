"""Lazy single-model inference and auditable V2-derived candidate scoring."""
import copy
from pathlib import Path
import cv2
import numpy as np
from echo_fov import fastsam_geometry as v2
from .config import v2_config
from .models import digest


class CandidateGenerator:
    def __init__(self, cfg):
        self.cfg, self.model, self.device = cfg, None, None

    def _load(self):
        if self.model is None:
            import torch
            from ultralytics import FastSAM
            if not Path(self.cfg['checkpoint']).is_file():
                raise FileNotFoundError('Local FastSAM checkpoint missing; automatic download disabled')
            if digest(self.cfg['checkpoint']) != self.cfg['checkpoint_sha256']:
                raise ValueError('Checkpoint differs from frozen V2 FastSAM-S provenance')
            torch.manual_seed(self.cfg['seed'])
            self.device = self.cfg['device']
            if self.device == 'auto':
                self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
            if self.cfg['half'] and not str(self.device).startswith(('cuda','0','1','2','3')):
                raise ValueError('Mixed precision requires a CUDA device')
            self.model = FastSAM(self.cfg['checkpoint'])

    def generate(self, frames, prompts):
        import torch
        self._load()
        batch = self.cfg['batch_size']
        for start in range(0,len(frames),batch):
            with torch.inference_mode():
                results = self.model(frames[start:start+batch], device=self.device,
                    imgsz=self.cfg['image_size'],conf=self.cfg['confidence'],
                    retina_masks=True,verbose=False,half=self.cfg['half'])
                if len(results) != len(frames[start:start+batch]):
                    raise RuntimeError('FastSAM batch length mismatch')
                for offset, result in enumerate(results):
                    p = prompts[start+offset]
                    # Snapshot everything before native prompt filtering, which may mutate Results.
                    masks = [] if result.masks is None else result.masks.data.detach().cpu().numpy()>.5
                    confidence = [] if result.boxes is None else result.boxes.conf.detach().cpu().numpy().tolist()
                    prompted = self.model.predictor.prompt([copy.deepcopy(result)],
                        bboxes=p['bboxes'],points=p['points'],labels=p['labels'])
                    pm = [] if prompted[0].masks is None else prompted[0].masks.data.detach().cpu().numpy()>.5
                    keys = {m.tobytes() for m in pm}
                    yield [(m, float(confidence[i]) if i<len(confidence) else 0., m.tobytes() in keys)
                           for i,m in enumerate(masks)]
                    del prompted, pm, masks
            del results
            # Predictor may retain its latest GPU Results even after local deletion.
            self.model.predictor.results = None


def score_candidates(raw, evidence, prior, prompts, rois, cfg):
    ranked = []
    dynamic,support = evidence['dynamic'],evidence['support']
    gates,w = cfg['candidate_hard_gates'],cfg['candidate_weights']
    for index,(original,confidence,eligible) in enumerate(raw):
        mask = cv2.resize(original.astype('uint8'), (prior.shape[1],prior.shape[0]),interpolation=cv2.INTER_NEAREST).astype(bool)
        old = v2.score_candidate(mask,dynamic,prior,prompts,None,v2_config(cfg))
        area = max(1,int(mask.sum()))
        box = np.zeros_like(mask)
        x0,y0,x1,y1 = prompts['bboxes'][0]
        box[y0:y1,x0:x1] = True
        contours,_ = cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        perimeter = sum(cv2.arcLength(c,True) for c in contours)
        info = dict(candidate_id=index, v2_score=old['score'], native_prompt_eligible=eligible,
            dynamic_support_recall=float((mask & support).sum()/max(1,support.sum())),
            dynamic_precision_proxy=float(dynamic[mask].sum()/area),
            positive_point_coverage=old['positive_point_coverage'],negative_point_inclusion=old['negative_point_penalty'],
            loose_box_agreement=float((mask & box).sum()/area),coarse_geometry_agreement=old['geometry_agreement'],
            temporal_agreement=old['temporal_iou'],largest_component_ratio=old['connectedness'],
            mask_area_ratio=float(mask.mean()),UI_leakage=float((mask & rois['interface']).sum()/area),
            right_depth_scale_leakage=float((mask & rois['depth_scale']).sum()/area),
            upper_right_UI_leakage=float((mask & rois['upper_right_ui']).sum()/area),
            outside_prior_fraction=old['outside_fan_penalty'],far_outside_fraction=old['far_outside_fraction'],
            boundary_complexity=float(perimeter**2/(4*np.pi*area)),appendage_penalty=old['thin_appendage_penalty'],
            FastSAM_model_confidence=confidence,area_plausibility=float(old['area_plausible']))
        # Default coefficients reproduce V2's emphasis; confidence is deliberately tiny.
        info['weighted_dynamic_coverage'] = old['dynamic_coverage']
        info['prompt_UI_leakage'] = old['ui_leakage_penalty']
        total = sum(weight*info[name] for name,weight in w.items())
        reasons = [r for r in old['rejection_reason'].split(';') if r]
        for bad,reason in [(not eligible,'native_prompt_rejected'),
            (info['dynamic_support_recall']<gates['min_dynamic_recall'],'poor_dynamic_core'),
            (info['negative_point_inclusion']>gates['max_negative'],'negative_prompt_hit'),
            (info['UI_leakage']>gates['max_ui'],'severe_ui'),
            (info['outside_prior_fraction']>gates['max_outside'],'outside_prior'),
            (total<gates['min_score'],'low_score')]:
            if bad: reasons.append(reason)
        info.update(score=float(total),total_heuristic_candidate_score=float(total),
                    accepted=not reasons,rejection_reason=';'.join(sorted(set(reasons))))
        ranked.append((info,mask))
    return sorted(ranked,key=lambda item:item[0]['score'],reverse=True)
