#!/usr/bin/env python3
"""Bounded EV9V FastSAM pilot. Never implicitly starts a dataset-wide run."""
import argparse
import csv
import gc
import hashlib
import json
import logging
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from echo_fov.fastsam_geometry import make_prompts, temporal_path
from echo_fov.fan_boundaries import (ALGORITHM_VERSION, BOUNDARIES, build_evidence,
    estimate_boundaries, evidence_support, rasterize, score_boundary_candidate,
    optional_fastsam_refinement)

EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv'}
TERMINAL = {'completed', 'failed_with_documented_reason', 'previously_completed_and_verified'}


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r)) or ['video_id', 'failure_message']
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def load_pilot_records(source, destination):
    """An external manifest fixes selection; local records retain resume state."""
    requested=read_csv(source)
    if destination.exists() and source.resolve()!=destination.resolve():
        local=read_csv(destination)
        identity=lambda rows:[(r['video_id'],r['relative_input_path']) for r in rows]
        if identity(local)!=identity(requested):
            raise ValueError('Existing output pilot differs from the requested manifest')
        return local
    return requested


def discover(root):
    return sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)


def metadata(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError('Video cannot be opened')
        n, fps, w, h = [cap.get(p) for p in (cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FPS,
                                             cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
        if n < 1 or fps <= 0 or w < 1 or h < 1:
            raise ValueError('Invalid video metadata')
        return dict(frame_count=int(n), fps=fps, width=int(w), height=int(h), duration=n/fps)
    finally:
        cap.release()


def inventory(root, output):
    labels = {}
    for p in sorted((root / 'raw').glob('*labeled.txt')) + sorted((root.parent / 'raw').glob('*labeled.txt')):
        for line in p.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2:
                labels[parts[0]] = parts[1]
    rows = []
    for p in discover(root):
        rel = p.relative_to(root).as_posix()
        row = dict(video_id=hashlib.sha256(rel.encode()).hexdigest()[:16], input_path=str(p),
                   relative_input_path=rel, output_path=str(output / 'videos' / rel),
                   view_label=labels.get(p.stem, p.parent.name if p.parent.name.upper() in
                       {'PLAX', 'PLHLA', 'A4C', 'A5C', 'A2C', 'SC4C', 'PASA', 'PMPALA', 'PMVLSA', 'PPMLSA', 'PMASA'} else ''),
                   file_size=p.stat().st_size, processing_status='discovered', failure_message='')
        try:
            row.update(metadata(p))
        except Exception as e:
            row.update(failure_message=str(e))
        rows.append(row)
    return rows


def select(rows, size, seed):
    if len(rows) < size:
        raise ValueError(f'Need exactly {size} videos; only {len(rows)} discovered')
    rng = random.Random(seed)
    groups = {}
    stratified = any(r['view_label'] for r in rows)
    if not stratified:
        return [dict(row, pilot_index=i+1, processing_status='pending',
                     reason_for_inclusion='fixed-seed random sample; no view labels available', seed=seed)
                for i, row in enumerate(rng.sample(rows, size))]
    for row in rows:
        groups.setdefault(row['view_label'] if stratified else '', []).append(row)
    # Round-robin view allocation; duration thirds rotate within each view.
    buckets = {}
    for label, group in sorted(groups.items()):
        ordered = sorted(group, key=lambda r: float(r.get('duration', 0)))
        thirds = [list(a) for a in np.array_split(np.array(ordered, dtype=object), 3)]
        for b in thirds:
            rng.shuffle(b)
        buckets[label] = thirds
    labels = sorted(buckets)
    rng.shuffle(labels)
    chosen = []
    round_number = 0
    while len(chosen) < size:
        for label in labels:
            thirds = buckets[label]
            order = [(round_number+i) % 3 for i in range(3)]
            b = next((thirds[i] for i in order if thirds[i]), None)
            if b:
                row = dict(b.pop())
                row.update(pilot_index=len(chosen)+1, processing_status='pending',
                           reason_for_inclusion=('view-stratified; duration-third rotation' if stratified else
                                                 'seeded random within duration thirds; no view labels'), seed=seed)
                chosen.append(row)
            if len(chosen) == size:
                break
        round_number += 1
    return chosen


def iou(a, b):
    return float(np.logical_and(a, b).sum() / max(1, np.logical_or(a, b).sum()))


def clean(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'), 8)
    if n <= 1:
        return mask.astype(bool)
    largest = (labels == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype('uint8')
    return cv2.morphologyEx(largest, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)


def sample_video(path, count):
    if count < 3:
        raise ValueError('sample-frames must be at least 3')
    # Decode scan stores only usable indices, never the entire video.
    cap = cv2.VideoCapture(str(path))
    ids = []
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ids.append(index)
        index += 1
    cap.release()
    if not ids:
        raise ValueError('No usable decoded frames')
    positions = set(np.linspace(0, len(ids)-1, min(count, len(ids))).round().astype(int))
    positions.update([0, len(ids)//2, len(ids)-1])
    if len(positions) > count:
        removable = sorted(positions - {0, len(ids)//2, len(ids)-1})
        positions.remove(removable[len(removable)//2])
    selected = {ids[p] for p in positions}
    cap = cv2.VideoCapture(str(path))
    frames, indices = [], []
    try:
        for index in range(len(ids)):
            ok, frame = cap.read()
            if not ok:
                raise ValueError('Video decode changed between passes')
            if index in selected:
                frames.append(frame)
                indices.append(index)
    finally:
        cap.release()
    return indices, frames, len(ids)


def dynamic_map(frames):
    gray = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]).astype(np.float32)
    evidence = np.std(gray, axis=0)
    return np.clip(evidence / max(float(np.percentile(evidence, 95)), 1), 0, 1)


def candidate_score(mask, dynamic, previous, cfg, field=None, prompts=None):
    field = dynamic > .2 if field is None else field
    if prompts is None:
        prompts = make_prompts(field, np.zeros((*mask.shape,3), np.uint8))
    return score_boundary_candidate(mask, dynamic, field, prompts, previous, cfg)


def evidence_segments(frames, cfg):
    """Persistent image-evidence layout changes, independent of templates/SAM."""
    evidence=build_evidence(frames,cfg)
    local=[]
    for e in evidence['per_frame']:
        local.append(evidence_support(e,evidence['exclusion'],cfg))
    return stable_segments(local,cfg.get('layout_iou',.55))


def stable_segments(masks, threshold):
    boundaries = [0]
    # Require persistence across two samples to avoid splitting on isolated failures.
    for i in range(2, len(masks)-1):
        if (masks[i-1].any() and masks[i].any() and masks[i+1].any()
                and iou(masks[i-1], masks[i]) < threshold
                and iou(masks[i], masks[i+1]) >= threshold
                and iou(masks[boundaries[-1]], masks[i]) < threshold):
            boundaries.append(i)
    return list(zip(boundaries, boundaries[1:]+[len(masks)]))


def save_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise IOError(f'Cannot write {path}')


def overlay(frame, mask):
    result = frame.copy()
    contours, _ = cv2.findContours(mask.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result, contours, -1, (0, 255, 0), 1)
    return result


def panel(frame, title):
    img = cv2.resize(frame, (320, 240))
    cv2.rectangle(img, (0, 0), (320, 22), (0, 0, 0), -1)
    cv2.putText(img, title, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
    return img


def boundary_overlay(frame, curves):
    image=frame.copy()
    for name,color in [('left',(255,160,0)),('right',(0,180,255)),('bottom',(0,255,0))]:
        for i,value in enumerate(curves[name]):
            if np.isfinite(value):
                x,y=(i,int(round(value))) if name=='bottom' else (int(round(value)),i)
                cv2.circle(image,(x,y),1,color,-1)
    return image


def previous_mask(row, frame_number, shape, cfg):
    root=cfg.get('previous_output')
    if not root or not row.get('relative_input_path'):
        return np.zeros(shape,bool),False
    folder=Path(root)/'videos'/row['relative_input_path']
    try:
        for s in read_csv(folder/'segment_summary.csv'):
            if int(s['start_frame'])<=frame_number<int(s['end_frame_exclusive']):
                mask=cv2.imread(str(folder/'segments'/f'segment_{int(s["segment_id"]):03d}'/'cleaned_consensus_mask.png'),0)
                if mask is not None and mask.shape==shape:
                    return mask>0,True
    except (OSError,ValueError,KeyError):
        pass
    return np.zeros(shape,bool),False


def save_boundary_data(folder, result, final_curves, indices):
    arrays={}
    rows=[]
    sources=[('aggregated_map',-1,result['aggregated']),('temporal_median',-1,result['median']),
             ('smoothed',-1,result['smoothed']),('final',-1,final_curves)]
    sources += [('sampled_frame',index,curves) for index,curves in zip(indices,result['raw'])]
    for source,index,curves in sources:
        for name,values in curves.items():
            arrays[f'{source}_{index}_{name}']=values
            rows.extend(dict(source=source,frame_number=index,boundary=name,axis_position=i,
                             coordinate=float(v) if np.isfinite(v) else '') for i,v in enumerate(values))
    np.savez_compressed(folder/'boundary_estimates.npz',**arrays)
    write_csv(folder/'boundary_estimates.csv',rows)


def process(row, model, cfg, args):
    import torch
    out = Path(row['output_path'])
    out.mkdir(parents=True, exist_ok=True)
    (out/'run_config.yaml').write_text(yaml.safe_dump({**cfg, 'algorithm_version':ALGORITHM_VERSION,'input_path': row['input_path'],
        'sample_frames': args.sample_frames, 'device': args.device, 'output_level': args.output_level,
        'model': getattr(args, 'model', 'test-model'), 'seed': getattr(args, 'seed', 325)}))
    indices, frames, decoded_count = sample_video(row['input_path'], args.sample_frames)
    if decoded_count != int(row['frame_count']):
        raise ValueError(f'Decoded {decoded_count} of expected {row["frame_count"]} frames')
    masks, metrics, tops, prompt_records = [], [], [], []
    segments, finals, raws, boundary_results = [], [], [], []
    for sid, (start, end) in enumerate(evidence_segments(frames,cfg)):
        segment_frames=frames[start:end]
        boundary_result=estimate_boundaries(segment_frames,cfg)
        evidence=boundary_result['evidence']
        field=boundary_result['mask']
        dynamic=evidence['dynamic']
        combined=evidence['combined']
        static_ui=evidence['exclusion']
        segout = out/'segments'/f'segment_{sid:03d}'
        segout.mkdir(parents=True,exist_ok=True)
        save_image(segout/'image_boundary_mask.png',field.astype('uint8')*255)
        save_image(segout/'static_interface_exclusion.png',static_ui.astype('uint8')*255)
        for key in ['dynamic','static','combined']:
            save_image(segout/f'{key}_evidence_map.png',(evidence[key]*255).astype('uint8'))
        candidate_sets, segment_counts, diagnostic_scores = [], [], []
        previous=None
        for index,frame in zip(indices[start:end],segment_frames):
            prompts=make_prompts(field,frame,int(cfg.get('boundary_band_px',3)),static_ui)
            prompt_records.append(prompts)
            candidates,prompt_masks=[],[]
            if model is not None:
                try:
                    with torch.inference_mode():
                        results=model(frame,device=args.device,imgsz=cfg['image_size'],conf=cfg['confidence'],
                                      retina_masks=True,verbose=False)
                        prompted = model.predictor.prompt(results,bboxes=prompts['bboxes'],
                            points=prompts['points'],labels=prompts['labels']) if hasattr(model,'predictor') else results
                    candidates=[] if results[0].masks is None else results[0].masks.data.cpu().numpy()>.5
                    prompt_masks=[] if prompted[0].masks is None else prompted[0].masks.data.cpu().numpy()>.5
                    del results,prompted
                except Exception:
                    logging.exception('Optional FastSAM failed for %s frame %s; retaining image evidence',row['video_id'],index)
            prompt_keys={m.tobytes() for m in prompt_masks}
            ranked=[]
            for ci,original_mask in enumerate(candidates):
                mask=cv2.resize(original_mask.astype('uint8'),(frame.shape[1],frame.shape[0]),interpolation=cv2.INTER_NEAREST).astype(bool)
                info=candidate_score(mask,combined,previous,cfg,field,prompts)
                info.update(candidate_id=ci,native_prompt_eligible=original_mask.tobytes() in prompt_keys)
                if not info['native_prompt_eligible']:
                    info['accepted']=False
                    info['rejection_reason']+=';native_prompt_rejected'
                ranked.append((info,mask))
                if args.output_level=='full':
                    save_image(out/'candidate_diagnostics'/f'{index:06d}'/f'candidate_{ci:03d}.png',mask.astype('uint8')*255)
            ranked.sort(key=lambda x:x[0]['score'],reverse=True)
            usable=[r for r in ranked if r[0]['accepted']][:5]
            candidate_sets.append(usable)
            segment_counts.append(len(candidates))
            diagnostic_scores.append([r[0] for r in ranked])
            tops.append([m for _,m in ranked[:3]])
            if usable:
                previous=usable[0][1]
            if args.output_level=='full':
                path=out/'candidate_diagnostics'/f'{index:06d}'
                write_csv(path/'scores.csv',[r[0] for r in ranked])
                (path/'prompts.json').write_text(json.dumps(prompts,indent=2))
            del candidates,prompt_masks,ranked
        path=temporal_path(candidate_sets,field,cfg.get('temporal_path_weight',.35))
        segment_masks=[]
        for offset,item in enumerate(path):
            selected=item[1] if item else np.zeros_like(field)
            segment_masks.append(selected)
            masks.append(selected)
            info=dict(item[0]) if item else dict(score=0.,area_ratio=0.,rejection_reason='no_valid_candidate; image_boundaries_retained')
            info.update(frame_number=indices[start+offset],candidate_count=segment_counts[offset],usable_candidate=item is not None,
                        selected_candidate_id=item[0]['candidate_id'] if item else -1,segment_sample_index=offset)
            metrics.append(info)
            if args.output_level=='full':
                scores=diagnostic_scores[offset]
                for s in scores:
                    s['temporally_selected']=s['candidate_id']==info['selected_candidate_id']
                write_csv(out/'candidate_diagnostics'/f'{indices[start+offset]:06d}'/'scores.csv',scores)
        final,curves,boundary_info=optional_fastsam_refinement(boundary_result,segment_masks,cfg)
        raw=rasterize(boundary_result['median'],field.shape,static_ui)
        save_boundary_data(segout,boundary_result,curves,indices[start:end])
        (segout/'boundary_summary.json').write_text(json.dumps(boundary_info,indent=2))
        boundary_result['final_curves']=curves
        begin = 0 if start == 0 else (indices[start-1]+indices[start])//2+1
        finish = decoded_count if end == len(indices) else (indices[end-1]+indices[end])//2+1
        for name, data in [('raw_consensus_mask', raw), ('cleaned_consensus_mask', final)]:
            save_image(segout/f'{name}.png', np.clip(data*255, 0, 255).astype('uint8'))
        temporal = [iou(rasterize(b,field.shape,static_ui),raw) for b in boundary_result['raw']]
        confidence = boundary_info['evidence_coverage']
        segments.append(dict(segment_id=sid, start_frame=begin, end_frame_exclusive=finish,
                             mask_area_ratio=float(final.mean()), average_temporal_iou=float(np.mean(temporal)),
                             minimum_temporal_iou=min(temporal), confidence=confidence,
                             low_confidence=boundary_info['review_required'] or confidence < .85,
                             boundary_review_required=boundary_info['review_required'],
                             boundary_method=boundary_info['method'],geometry_fallback=False,
                             fastsam_used=boundary_info['fastsam_used'],
                             no_valid_fastsam_candidate=boundary_info['no_valid_fastsam_candidate'],
                             static_ui_pixels_retained=int((final & static_ui).sum()),
                             evidence_coverage=confidence,
                             dynamic_coverage=float(dynamic[final].sum()/max(1, dynamic.sum()))))
        finals.append(final)
        raws.append(raw)
        boundary_results.append(boundary_result)
        for j in range(start, end):
            metrics[j].update(segment_id=sid, consensus_iou=temporal[j-start],
                              fastsam_to_field_iou=iou(masks[j],field),
                              consensus_area_ratio=float(raw.mean()), cleaned_area_ratio=float(final.mean()),
                              cleaned_dynamic_coverage=float(dynamic[final].sum()/max(1, dynamic.sum())))
    write_csv(out/'frame_metrics.csv', metrics)
    write_csv(out/'segment_summary.csv', segments)
    if not all(m.any() for m in finals):
        raise ValueError('No usable consensus mask for one or more segments')
    contacts = []
    if args.output_level != 'minimal':
        for index, frame, selected, top, metric in zip(indices, frames, masks, tops, metrics):
            sid = metric['segment_id']
            final, raw = finals[sid], raws[sid]
            save_image(out/'sampled_frames'/f'{index:06d}.png', frame)
            save_image(out/'selected_frame_masks'/f'{index:06d}.png', selected.astype('uint8')*255)
            result=boundary_results[sid]
            evidence=result['evidence']
            old,available=previous_mask(row,index,final.shape,cfg)
            metric['previous_v2_mask_available']=available
            if available:
                save_image(out/'previous_v2_masks'/f'{index:06d}.png',old.astype('uint8')*255)
            maps=[panel(cv2.applyColorMap((evidence[k]*255).astype('uint8'),cv2.COLORMAP_TURBO),title)
                  for k,title in [('dynamic','Median absolute differences'),('static','Static intensity + texture'),('combined','Combined field evidence')]]
            panels=[panel(frame,f'Original {index}'),*maps,
                    panel(boundary_overlay(frame,result['raw'][metric['segment_sample_index']]),'Raw frame row/column edges'),
                    panel(boundary_overlay(frame,result['aggregated']),'Aggregated-map edges'),
                    panel(boundary_overlay(frame,result['median']),'Temporal MEDIAN coordinates'),
                    panel(boundary_overlay(frame,result['smoothed']),'Conservatively smoothed edges'),
                    panel(overlay(frame,final),'Final observed-boundary mask'),
                    panel(overlay(frame,old),'Previous v2 mask' if available else 'Previous v2 mask unavailable'),
                    panel(overlay(frame,selected),'Optional raw FastSAM'),panel(frame*final[...,None],'Final masked frame'),
                    panel(cv2.cvtColor(final.astype('uint8')*255,cv2.COLOR_GRAY2BGR),'Final binary mask'),
                    panel(overlay(frame,evidence['exclusion']),'Static interface exclusion'),
                    panel(overlay(frame,result['mask']),'Image evidence before FastSAM')]
            diagnostic = np.vstack([np.hstack(panels[k:k+3]) for k in range(0,len(panels),3)])
            save_image(out/'candidate_diagnostics'/f'frame_{index:06d}.png', diagnostic)
            contacts.append(panel(overlay(frame, final), f'{index}: segment {sid} score {metric["score"]:.2f}'))
        while len(contacts) % 5:
            contacts.append(np.zeros_like(contacts[0]))
        save_image(out/'sampled_frames_contact_sheet.png', np.vstack([np.hstack(contacts[k:k+5]) for k in range(0, len(contacts), 5)]))
        write_csv(out/'frame_metrics.csv',metrics)
    h, w = frames[0].shape[:2]
    cap = cv2.VideoCapture(row['input_path'])
    writer = cv2.VideoWriter(str(out/'masked_video.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), float(row['fps']), (w, h))
    preview = cv2.VideoWriter(str(out/'mask_overlay_preview.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), min(10., float(row['fps'])), (w*2, h)) if args.output_level != 'minimal' else None
    try:
        if not writer.isOpened() or (preview is not None and not preview.isOpened()):
            raise IOError('Video writer could not open')
        sid = 0
        for index in range(decoded_count):
            ok, frame = cap.read()
            if not ok:
                raise IOError(f'Decode failed at frame {index}')
            while index >= segments[sid]['end_frame_exclusive']:
                sid += 1
            masked = frame*finals[sid][..., None]
            writer.write(masked)
            if preview is not None and index % max(1, int(float(row['fps'])/10)) == 0:
                pair = np.hstack([overlay(frame, finals[sid]), masked])
                label = f'Frame {index} segment {sid}' + (' LOW CONFIDENCE' if segments[sid]['low_confidence'] else '')
                cv2.putText(pair, label, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 255), 1)
                preview.write(pair)
    finally:
        cap.release()
        writer.release()
        if preview is not None:
            preview.release()
    temporal = [m['consensus_iou'] for m in metrics]
    score = float(np.mean([s['evidence_coverage'] for s in segments]))
    coverage = float(np.mean([s['dynamic_coverage'] for s in segments]))
    category = 'FAIL_INCOMPLETE_FAN' if score < .9 else ('FAIL_OTHER' if any(s['boundary_review_required'] for s in segments) else 'PASS_WITH_MINOR_ISSUES')
    quality = dict(video_id=row['video_id'], usable_mask=True, temporal_segments=len(segments),
                   automatic_quality_score=score, automatic_review_category=category, human_review_category='',
                   selected_mask_area_ratio=float(np.mean([s['mask_area_ratio'] for s in segments])),
                   average_temporal_iou=float(np.mean(temporal)), minimum_temporal_iou=min(temporal),
                   dynamic_pixel_coverage=coverage, average_candidates=float(np.mean([m['candidate_count'] for m in metrics])),
                   no_usable_candidate_proportion=float(np.mean([not m['usable_candidate'] for m in metrics])),
                   manual_review_required=True, text_outside_fan_removed='unreviewed', spectral_panels_excluded='unreviewed',
                   color_doppler_preserved='unreviewed', true_ultrasound_removed='unreviewed', outside_interface_retained='unreviewed',
                   fastsam_alone_area=float(np.mean([m.mean() for m in masks])),
                   dynamic_evidence_area=float(np.mean([(r['evidence']['dynamic'] > .2).mean() for r in boundary_results])),
                   temporal_consensus_area=float(np.mean([m.mean() for m in raws])),
                   final_boundary_mask_area=float(np.mean([m.mean() for m in finals])),
                   geometry_fallback=False,boundary_method='independent_temporal_median_boundaries',
                   evidence_only_segments=sum(not s['fastsam_used'] for s in segments),
                   combined_evidence_coverage=score,
                   boundary_instability_flag=min(temporal)<.5,
                   static_ui_pixels_retained=sum(s['static_ui_pixels_retained'] for s in segments),
                   algorithm_version=ALGORITHM_VERSION)
    (out/'quality.json').write_text(json.dumps(quality, indent=2))
    (out/'run.log').write_text(f'Processed {decoded_count} frames; {len(indices)} sampled; {len(segments)} segments. Human review required.\n')
    return quality


def verified(row, level):
    out = Path(row['output_path'])
    try:
        quality=json.loads((out/'quality.json').read_text())
        segments = read_csv(out/'segment_summary.csv')
        frame_metrics = read_csv(out/'frame_metrics.csv')
        assert segments and frame_metrics
        assert (out/'run.log').read_text() and yaml.safe_load((out/'run_config.yaml').read_text())
        for s in segments:
            names=['raw_consensus_mask','cleaned_consensus_mask','dynamic_evidence_map']
            names += ['static_evidence_map','combined_evidence_map','image_boundary_mask','static_interface_exclusion'] if quality.get('algorithm_version')==ALGORITHM_VERSION else ['consensus_probability_map']
            for name in names:
                assert cv2.imread(str(out/'segments'/f'segment_{int(s["segment_id"]):03d}'/f'{name}.png')) is not None
            if quality.get('algorithm_version')=='geometry_boundary_v2':
                folder=out/'segments'/f'segment_{int(s["segment_id"]):03d}'
                assert cv2.imread(str(folder/'fitted_geometry_mask.png')) is not None
                assert json.loads((folder/'geometry_fit.json').read_text())['family'] in {'sector','truncated_sector','trapezoid','rectangle'}
            if quality.get('algorithm_version')==ALGORITHM_VERSION:
                folder=out/'segments'/f'segment_{int(s["segment_id"]):03d}'
                assert json.loads((folder/'boundary_summary.json').read_text())['geometry_fallback'] is False
                assert read_csv(folder/'boundary_estimates.csv')
                with np.load(folder/'boundary_estimates.npz') as boundaries:
                    assert 'final_-1_bottom' in boundaries.files
        for name in ['masked_video.mp4'] + (['mask_overlay_preview.mp4'] if level != 'minimal' else []):
            cap = cv2.VideoCapture(str(out/name))
            try:
                assert cap.isOpened() and cap.read()[0]
                if name == 'masked_video.mp4':
                    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == int(row['frame_count'])
            finally:
                cap.release()
        if level != 'minimal':
            assert cv2.imread(str(out/'sampled_frames_contact_sheet.png')) is not None
            for m in frame_metrics:
                index = int(m['frame_number'])
                for folder in ['sampled_frames', 'selected_frame_masks']:
                    assert cv2.imread(str(out/folder/f'{index:06d}.png')) is not None
                assert cv2.imread(str(out/'candidate_diagnostics'/f'frame_{index:06d}.png')) is not None
                if m.get('previous_v2_mask_available')=='True':
                    assert cv2.imread(str(out/'previous_v2_masks'/f'{index:06d}.png')) is not None
                if level == 'full':
                    scores = out/'candidate_diagnostics'/f'{index:06d}'/'scores.csv'
                    assert scores.exists()
                    for c in read_csv(scores):
                        assert cv2.imread(str(scores.parent/f'candidate_{int(c["candidate_id"]):03d}.png')) is not None
        return True
    except Exception:
        return False


def aggregate(output, rows, discovered):
    qualities, reviews = [], []
    for row in rows:
        p = Path(row['output_path'])/'quality.json'
        q = json.loads(p.read_text()) if p.exists() and row['processing_status'] in TERMINAL-{'failed_with_documented_reason'} else dict(video_id=row['video_id'], usable_mask=False, automatic_quality_score=0, automatic_review_category='FAIL_NO_MASK', manual_review_required=True)
        qualities.append(q)
        reviews.append(dict(video_id=row['video_id'], relative_path=row['relative_input_path'], view_label=row['view_label'],
                            duration=row.get('duration', ''), processing_status=row['processing_status'],
                            automatic_quality_score=q['automatic_quality_score'], automatic_review_category=q['automatic_review_category'],
                            human_review_category='', fan_boundary_complete='', true_ultrasound_pixels_removed='', outside_text_retained='',
                            spectral_doppler_panel_retained='', color_doppler_preserved='', mask_temporally_stable='', notes=''))
    review_path = output/'ev9v_pilot_manual_review.csv'
    existing = {r['video_id']: r for r in read_csv(review_path)} if review_path.exists() else {}
    human_fields = ['human_review_category', 'fan_boundary_complete', 'true_ultrasound_pixels_removed', 'outside_text_retained', 'spectral_doppler_panel_retained', 'color_doppler_preserved', 'mask_temporally_stable', 'notes']
    for r in reviews:
        for k in human_fields:
            r[k] = existing.get(r['video_id'], {}).get(k, '')
    write_csv(review_path, reviews)
    write_csv(output/'pilot_mask_quality_summary.csv', qualities)
    write_csv(output/'pilot_failures.csv', [r for r in rows if r['processing_status'] == 'failed_with_documented_reason'])
    write_csv(output/'pilot_processing_summary.csv', [dict(total_discovered=discovered, selected=len(rows),
        completed=sum(r['processing_status']=='completed' for r in rows),
        previously_completed_and_verified=sum(r['processing_status']=='previously_completed_and_verified' for r in rows),
        failed=sum(r['processing_status']=='failed_with_documented_reason' for r in rows),
        pending=sum(r['processing_status'] not in TERMINAL for r in rows), manual_review_required=len(rows),
        multiple_segments=sum(int(q.get('temporal_segments', 0)) > 1 for q in qualities))])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--config', type=Path, default=Path('configs/fastsam_fan.yaml'))
    p.add_argument('--model', default='FastSAM-s.pt')
    p.add_argument('--device', default='auto')
    p.add_argument('--sample-frames', type=int, default=25)
    p.add_argument('--pilot-size', type=int, default=20)
    p.add_argument('--seed', type=int, default=325)
    p.add_argument('--pilot-manifest', type=Path)
    p.add_argument('--previous-output',type=Path,help='Previous v2 output root; used only for diagnostic comparison')
    p.add_argument('--fastsam',action=argparse.BooleanOptionalAction,default=None,help='Enable/disable optional FastSAM boundary evidence')
    p.add_argument('--output-level', choices=['minimal', 'standard', 'full'], default='full')
    for flag in ('resume', 'force', 'dry-run', 'recursive', 'retry-failed'):
        p.add_argument('--'+flag, action='store_true')
    p.add_argument('--limit', type=int)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--workers', type=int, default=1)
    args = p.parse_args()
    if args.pilot_size != 20 or args.limit or args.batch_size != 1 or args.workers != 1:
        p.error('This pilot is bounded to exactly 20 videos, sequential processing; no limit/batching override')
    if args.sample_frames < 3:
        p.error('--sample-frames must be >= 3')
    args.input, args.output = args.input.resolve(), args.output.resolve()
    if (args.output/'pilot_run_config.yaml').exists() and yaml.safe_load((args.output/'pilot_run_config.yaml').read_text()).get('algorithm_version')!=ALGORITHM_VERSION:
        p.error('Boundary revision requires a new output directory; older pilots cannot be overwritten')
    if Path(args.model).name!='FastSAM-s.pt':
        p.error('This pilot revision uses FastSAM-s.pt only')
    if args.output.is_relative_to(args.input):
        p.error('Output must be outside input to prevent rediscovery')
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=args.output/'pilot_run.log', level=logging.INFO, format='%(asctime)s %(message)s')
    cfg = yaml.safe_load(args.config.read_text())
    cfg['algorithm_version']=ALGORITHM_VERSION
    if args.previous_output:
        cfg['previous_output']=str(args.previous_output.resolve())
    if cfg.get('previous_output') and args.output==Path(cfg['previous_output']).resolve():
        p.error('Output must differ from the previous comparison output')
    if args.fastsam is not None:
        cfg['use_fastsam']=args.fastsam
    all_rows = inventory(args.input, args.output)
    write_csv(args.output/'ev9v_all_videos_manifest.csv', all_rows)
    manifest = args.output/'ev9v_pilot_20_manifest.csv'
    source = args.pilot_manifest or (manifest if manifest.exists() else None)
    rows = load_pilot_records(source,manifest) if source else select(all_rows, args.pilot_size, args.seed)
    if len(rows) != 20 or len({r['video_id'] for r in rows}) != 20:
        raise ValueError('Pilot manifest must contain exactly 20 unique videos')
    for row in rows:
        path = Path(row['input_path']).resolve()
        rel = path.relative_to(args.input).as_posix()
        new_output=str(args.output/'videos'/rel)
        if row.get('output_path')!=new_output:
            row.update(processing_status='pending',failure_message='',processing_seconds='')
        row.update(input_path=str(path), relative_input_path=rel, output_path=new_output)
    write_csv(manifest, rows)
    run_cfg = {**cfg, **{k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
               'discovered':len(all_rows), 'selection': ('view stratified and duration thirds; fixed seed'
                   if any(r['view_label'] for r in rows) else 'fixed-seed random; no view labels'),
               'source_manifest_sha256':hashlib.sha256(source.read_bytes()).hexdigest() if source else '',
               'limitations':'Observed boundaries are heuristic, not ground-truth labels. Completely invisible boundaries cannot be recovered reliably. Semantic QC requires human review.'}
    (args.output/'pilot_run_config.yaml').write_text(yaml.safe_dump(run_cfg))
    print(f'Discovered {len(all_rows)}; fixed pilot {len(rows)}', flush=True)
    for row in rows:
        print(f'{row["pilot_index"]}: {row["relative_input_path"]} -> {row["output_path"]}', flush=True)
    if args.dry_run:
        return
    import torch
    torch.set_num_threads(4)
    args.device = ('0' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    model, model_error = None, None
    if cfg.get('use_fastsam',True):
        try:
            from ultralytics import FastSAM
            model = FastSAM(args.model)
        except Exception as e:
            model_error = str(e)
            logging.warning('Optional FastSAM unavailable: %s; using image boundaries',model_error)
    for row in rows:
        start = time.monotonic()
        if args.retry_failed and row['processing_status'] != 'failed_with_documented_reason':
            continue
        try:
            if args.resume and not args.force and row['processing_status'] in {'completed', 'previously_completed_and_verified'} and verified(row, args.output_level):
                row['processing_status'] = 'previously_completed_and_verified'
            else:
                row.update(metadata(row['input_path']))
                process(row, model, cfg, args)
                if not verified(row, args.output_level):
                    raise IOError('Output verification failed')
                row.update(processing_status='completed', failure_message='')
        except Exception as e:
            row.update(processing_status='failed_with_documented_reason', failure_message=f'{type(e).__name__}: {e}')
            out = Path(row['output_path'])
            out.mkdir(parents=True, exist_ok=True)
            (out/'run.log').write_text(row['failure_message']+'\n')
            logging.exception('Video %s failed', row['video_id'])
        finally:
            row['processing_seconds'] = time.monotonic()-start
            write_csv(manifest, rows)
            aggregate(args.output, rows, len(all_rows))
            logging.info('%s %s %s', row['video_id'], row['processing_status'], row.get('failure_message', ''))
            print(row['pilot_index'], row['processing_status'], row.get('failure_message', ''), flush=True)
            gc.collect()
            if model is not None and getattr(model,'predictor',None) is not None:
                model.predictor.results=None
                model.predictor.batch=None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    assert all(r['processing_status'] in TERMINAL for r in rows), 'Pilot has nonterminal records'
    print('Pilot finished; stopping without processing any other videos.', flush=True)


if __name__ == '__main__':
    main()
