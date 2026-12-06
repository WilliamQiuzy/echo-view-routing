"""Sample-only analysis. This module never writes a processed video."""
import json
from pathlib import Path
import cv2
import numpy as np
from echo_fov import fastsam_geometry as v2
from .audit import analysis_path
from .candidates import score_candidates
from .crop import plan_crop
from .dynamic import evidence, sample_frames
from .geometry import choose_geometry, review_reasons
from .masking import dynamic_envelope, final_mask
from .models import atomic_json, digest
from .prompts import make_prompts, ui_rois
from .review import contact_sheet, save_image
from .temporal import stable_segments, select_path
from .components import component_diagnostics


def analyze_video(row,cfg,generator):
    before=Path(row['input_path']).stat()
    if before.st_size!=int(row['file_size_bytes']) or before.st_mtime_ns!=int(row['input_mtime_ns']):
        raise ValueError('Source video changed since frozen inventory')
    indices,frames=sample_frames(row)
    if len(indices)!=min(int(row['frame_count']),30): raise ValueError('Frozen sample count invalid')
    root=Path(cfg['output_root']); folder=root/'masks'/row['video_id']
    folder.mkdir(parents=True,exist_ok=True)
    segments,masks,diagnostics,artifacts,details=[],[],[],[],[]
    for sid,(start,end) in enumerate(stable_segments(frames,cfg)):
        subset=frames[start:end]
        ev=evidence(subset)
        envelope=False
        try:
            prior,_=v2.fit_fan_geometry(ev['support'],seed=cfg['seed'],peak=ev['peak'])
        except ValueError:
            prior=dynamic_envelope(ev['support'],ev['ui']); envelope=True
        prompts=[make_prompts(ev['support'],prior,f,ev['ui'],cfg) for f in subset]
        rois=ui_rois(subset,prior,cfg)
        sets,records,all_ranked=[],[],[]
        # Model/installation errors are explicit analysis failures, never silently hidden.
        for index,raw,p in zip(indices[start:end],generator.generate(subset,prompts),prompts):
            ranked=score_candidates(raw,ev,prior,p,rois,cfg)
            sets.append([r for r in ranked if r[0]['accepted']][:cfg['temporal_top_k']])
            records.append(dict(frame_index=index,prompts=p,candidates=[r[0] for r in ranked]))
            all_ranked.append(ranked)
        if len(sets)!=end-start: raise ValueError('Incomplete FastSAM results')
        path=select_path(sets,prior,cfg)
        selected=[item[1] if item else None for item in path]
        for record,item in zip(records,path):
            record['selected_candidate_id']=item[0]['candidate_id'] if item else None
        if not envelope:
            try: prior,info=choose_geometry(ev,selected,cfg)
            except ValueError: envelope=True
        if envelope:
            prior=dynamic_envelope(ev['support'],ev['ui'])
            info=dict(selected_geometry='unknown',family='unknown',score=0.,second_best_geometry='unknown',
                      second_best_score=None,geometry_score_margin=None,parameters={},family_scores={},
                      fit_failure='No supported V2 geometry; conservative dynamic convex envelope')
        final,probability,consensus=final_mask(prior,selected,ev,cfg)
        final_components,_=component_diagnostics(final)
        geometry_components,_=component_diagnostics(prior)
        fallback='dynamic_envelope_fallback' if envelope else ('geometry_fallback' if consensus['geometry_only_fallback'] else '')
        reasons=review_reasons(info,fallback,not any(item is not None for item in path),cfg)
        if final_components['meaningful_detached_component'] or geometry_components['meaningful_detached_component']:
            reasons.append('DETACHED_GEOMETRY_COMPONENT')
        valid=[m for m in selected if m is not None]
        stability=float(np.mean([v2.overlap(a,b) for a,b in zip(valid,valid[1:])])) if len(valid)>1 else 0.
        if stability<cfg['unstable_iou_threshold']: reasons.append('UNSTABLE_MASK')
        if not cfg['candidate_hard_gates']['min_area']<=final.mean()<=cfg['candidate_hard_gates']['max_area']:
            reasons.append('IMPLAUSIBLE_MASK_AREA')
        leakage=float((final & rois['interface']).sum()/max(1,final.sum()))
        if leakage>cfg['candidate_hard_gates']['max_ui']: reasons.append('SEVERE_UI_LEAKAGE')
        sfolder=folder/f'segment_{sid:03d}'
        arrays={'final':final.astype('uint8')*255,'geometry':prior.astype('uint8')*255,
                'dynamic_normalized':(ev['dynamic']*255).astype('uint8'),
                'dynamic_support':ev['support'].astype('uint8')*255,
                'dynamic_coarse':ev['coarse'].astype('uint8')*255,
                'ui_exclusion':ev['ui'].astype('uint8')*255,'consensus':(probability*255).astype('uint8')}
        for name,array in arrays.items():
            p=sfolder/(name+'.png'); save_image(p,array); artifacts.append(p)
        # Preserve exact normalized evidence as well as its lightweight visualization.
        dynamic_path=sfolder/'dynamic_normalized.npy'
        with dynamic_path.with_suffix('.npy.tmp').open('wb') as stream: np.save(stream,ev['dynamic'],allow_pickle=False)
        dynamic_path.with_suffix('.npy.tmp').replace(dynamic_path); artifacts.append(dynamic_path)
        prompt_path=sfolder/'evidence.json'
        atomic_json(prompt_path,dict(dynamic_parameters=ev['parameters'],sampled_frame_indices=indices[start:end],
                    frames=records,geometry=info,consensus=consensus,
                    final_components=final_components,geometry_components=geometry_components)); artifacts.append(prompt_path)
        begin=0 if start==0 else (indices[start-1]+indices[start])//2+1
        finish=int(row['frame_count']) if end==len(indices) else (indices[end-1]+indices[end])//2+1
        segments.append(dict(segment_id=sid,start_frame=begin,end_frame_exclusive=finish,
            mask_path=str(sfolder/'final.png'),geometry=info,fallback_source=fallback,
            review_reasons=sorted(set(reasons)),temporal_iou=stability,UI_leakage=leakage,
            final_components=final_components,geometry_components=geometry_components))
        masks.append(final)
        diagnostics.append(dict(dynamic=ev['dynamic'],geometry=prior,selected=dict(zip(indices[start:end],selected))))
        details.append((sfolder,records,all_ranked))
    reasons=sorted({reason for s in segments for reason in s['review_reasons']})
    if len(segments)>1:
        reasons.append('MULTIPLE_LAYOUTS')
        for segment in segments: segment['review_reasons'].append('MULTIPLE_LAYOUTS')
    crop=plan_crop(masks,cfg['crop_margin_percentage'],cfg['minimum_crop_margin_pixels'])
    union_components,_=component_diagnostics(np.logical_or.reduce(masks))
    largest_masks=[component_diagnostics(m)[1] for m in masks]
    comparison_crop=plan_crop(largest_masks,cfg['crop_margin_percentage'],cfg['minimum_crop_margin_pixels'])
    union_components['largest_components_only_crop_comparison']=comparison_crop
    union_components['detached_components_change_video_crop']=any(crop[k]!=comparison_crop[k]
        for k in ('crop_left','crop_top','crop_right','crop_bottom'))
    qc=root/'qc'/f"{row['video_id']}.jpg"
    contact_sheet(frames,indices,segments,masks,diagnostics,crop,cfg,qc); artifacts.append(qc)
    detailed_qc=root/'qc'/f"{row['video_id']}_detailed.jpg"
    contact_sheet(frames,indices,segments,masks,diagnostics,crop,cfg,detailed_qc,detailed=True)
    artifacts.append(detailed_qc)
    review=bool(reasons)
    if review or row['video_id'] in cfg['debug_video_ids'] or cfg['qc_output_level']=='debug':
        for sfolder,records,ranked_frames in details:
            for record,ranked in zip(records,ranked_frames):
                for score,mask in ranked:
                    p=sfolder/'candidates'/f"{record['frame_index']:06d}_{score['candidate_id']:03d}.png"
                    save_image(p,mask.astype('uint8')*255); artifacts.append(p)
    representative=max(segments,key=lambda s:s['end_frame_exclusive']-s['start_frame'])
    info=representative['geometry']
    row.update(selected_geometry=info['selected_geometry'],geometry_score=info['score'],
               second_best_geometry=info['second_best_geometry'],second_best_score=info['second_best_score'],
               geometry_score_margin=info['geometry_score_margin'],
               regular_fan=all(s['geometry']['selected_geometry'] in {'sector','truncated_sector'} for s in segments),
               nonregular_shape=any(s['geometry']['selected_geometry'] in {'trapezoid','rectangle','square'} for s in segments),
               review_required=review,review_reason=';'.join(reasons),number_of_segments=len(segments),
               final_mask_path=segments[0]['mask_path'],fallback_source=';'.join(sorted({s['fallback_source'] for s in segments if s['fallback_source']})),
               **{k:v for k,v in crop.items() if k!='mask_bbox'})
    stat=Path(row['input_path']).stat()
    if stat.st_size!=before.st_size or stat.st_mtime_ns!=before.st_mtime_ns:
        raise ValueError('Source changed during analysis')
    meta=dict(video_id=row['video_id'],config_sha256=cfg['config_sha256'],algorithm='geometry_boundary_v2_oct16_packaging',
              input_size=stat.st_size,input_mtime_ns=stat.st_mtime_ns,sampled_frame_indices=indices,segments=segments,
              crop=crop,components=union_components,review_required=review,review_reasons=reasons,
              artifacts={p.relative_to(root).as_posix():digest(p) for p in artifacts})
    if review:
        review_qc=Path(cfg['review_root'])/'qc'/f"{row['video_id']}.jpg"
        contact_sheet(frames,indices,segments,masks,diagnostics,crop,cfg,review_qc,detailed=True)
        atomic_json(Path(cfg['review_root'])/'metadata'/f"{row['video_id']}.json",meta)
    atomic_json(analysis_path(row,cfg),meta)
    return meta
