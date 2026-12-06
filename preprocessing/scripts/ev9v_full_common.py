"""Shared I/O for two distinct, frozen EV9V methods. No dataset discovery here."""
import hashlib
import json
import logging
import os
from pathlib import Path

import cv2
import numpy as np
import yaml

from run_fastsam_fan import (read_csv, write_csv, sample_video, stable_segments,
    evidence_segments, save_image, overlay, panel, iou)
from echo_fov import fastsam_geometry as geo
from echo_fov import fan_boundaries as boundary

VERSIONS = {'v2': 'geometry_boundary_v2', 'v3': boundary.ALGORITHM_VERSION}
TERMINAL = {'completed', 'failed_with_reason'}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def load_manifest(path):
    rows = read_csv(path)
    ids, paths = set(), set()
    for row in rows:
        rel = Path(row['relative_path'])
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError(f'Unsafe relative path: {rel}')
        if row['video_id'] in ids or str(rel) in paths:
            raise ValueError('Manifest identities and paths must be unique')
        if not Path(row['absolute_input_path']).is_absolute():
            raise ValueError('Manifest input paths must be absolute')
        ids.add(row['video_id'])
        paths.add(str(rel))
    if not rows:
        raise ValueError('Empty shared manifest')
    return rows


def video_dir(root, row):
    return Path(root)/'videos'/row['relative_path']


def geometry_field(frames, cfg):
    dynamic, support, coarse, info = geo.dynamic_prior(frames)
    peak = np.max([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames], axis=0)
    field, fit = geo.fit_fan_geometry(support, seed=cfg.get('seed', 325), peak=peak)
    ui = geo.static_interface_mask(frames)
    field &= ~ui
    return dict(mask=field, dynamic=dynamic, support=support, coarse=coarse,
                fit=fit, ui=ui, dynamic_info=info)


def geometry_segments(frames, cfg):
    """V2 layout detection from local geometry, independently of FastSAM.

    Restored orchestration: centered five-sample windows, the retained original
    geometry functions, and the original persistent-change detector. The old
    runner itself has no git checkpoint; this reconstruction is explicitly
    recorded and replay-checked against all saved v2 pilot outputs.
    """
    radius = cfg.get('layout_window_radius', 2)
    local = []
    for i in range(len(frames)):
        try:
            local.append(geometry_field(frames[max(0, i-radius):i+radius+1], cfg)['mask'])
        except ValueError:
            local.append(np.zeros(frames[0].shape[:2], bool))
    return stable_segments(local, cfg.get('layout_iou', .55))


def method_segments(method, frames, cfg):
    if method == 'v2':
        return geometry_segments(frames, cfg)
    if method == 'v3':
        return evidence_segments(frames, cfg)
    raise ValueError(f'Unknown method: {method}')


def prepare_segment(method, frames, cfg):
    if method == 'v2':
        result = geometry_field(frames, cfg)
        result['scoring_evidence'] = result['dynamic']
        return result
    if method == 'v3':
        result = boundary.estimate_boundaries(frames, cfg)
        result['ui'] = result['evidence']['exclusion']
        result['scoring_evidence'] = result['evidence']['combined']
        return result
    raise ValueError(f'Unknown method: {method}')


def rank_candidates(method, candidates, eligible, field, frame, previous, cfg):
    prompts = geo.make_prompts(field['mask'], frame, cfg.get('boundary_band_px', 3), field['ui'])
    scorer = geo.score_candidate if method == 'v2' else boundary.score_boundary_candidate
    ranked = []
    for ci, original in enumerate(candidates):
        mask = cv2.resize(original.astype('uint8'), (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        info = scorer(mask, field['scoring_evidence'], field['mask'], prompts, previous, cfg)
        info.update(candidate_id=ci, native_prompt_eligible=ci in eligible)
        if ci not in eligible:
            info['accepted'] = False
            info['rejection_reason'] += ';native_prompt_rejected'
        ranked.append((info, mask))
    ranked.sort(key=lambda r: r[0]['score'], reverse=True)
    return ranked, prompts


def finalize_segment(method, field, selected, cfg):
    if method == 'v2':
        raw, final, probability, info = geo.boundary_consensus(field['mask'], selected,
            field['dynamic'], cfg, field['ui'])
        return dict(raw=raw, final=final, probability=probability, info=info)
    final, curves, info = boundary.optional_fastsam_refinement(field, selected, cfg)
    return dict(raw=boundary.rasterize(field['median'], final.shape, field['ui']),
                final=final, curves=curves, info=info)


def predict_candidates(model, frame, field, cfg, device):
    import torch
    prompts = geo.make_prompts(field['mask'], frame, cfg.get('boundary_band_px', 3), field['ui'])
    with torch.inference_mode():
        results = model(frame, device=device, imgsz=cfg['image_size'], conf=cfg['confidence'],
                        retina_masks=True, verbose=False, half=False)
        prompted = model.predictor.prompt(results, bboxes=prompts['bboxes'],
                                          points=prompts['points'], labels=prompts['labels'])
    candidates = [] if results[0].masks is None else results[0].masks.data.cpu().numpy() > .5
    prompt_masks = [] if prompted[0].masks is None else prompted[0].masks.data.cpu().numpy() > .5
    keys = {m.tobytes() for m in prompt_masks}
    eligible = {i for i, m in enumerate(candidates) if m.tobytes() in keys}
    del results, prompted, prompt_masks
    return candidates, eligible


def interface_rois(frames):
    # Same fixed, persistent-visible audit regions as the v3 pilot comparison.
    gray = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames])
    visible = np.percentile(gray, 20, axis=0) > 10
    h, w = visible.shape
    depth, upper, other = [np.zeros_like(visible) for _ in range(3)]
    depth[int(.10*h):int(.96*h), int(.915*w):int(.97*w)] = True
    upper[int(.12*h):int(.31*h), int(.69*w):int(.91*w)] = True
    other[int(.05*h):int(.60*h), :int(.10*w)] = True
    other[:int(.10*h), int(.05*w):int(.95*w)] = True
    other[int(.955*h):] = True
    return dict(depth_scale=depth & visible, upper_right_ui=upper & visible,
                interface=(depth | upper | other) & visible)


def coverage(mask, evidence):
    total = float(evidence.sum())
    return float(evidence[mask].sum()/total) if total else 0.


def mask_metrics(mask, evidence, rois):
    result = dict(mask_area_ratio=float(mask.mean()), dynamic_coverage=coverage(mask, evidence['dynamic']),
                  static_content_coverage=coverage(mask, evidence['static']))
    for name, roi in rois.items():
        result[name+'_leakage'] = int((mask & roi).sum())
        result[name+'_leakage_fraction'] = float((mask & roi).sum()/max(1, roi.sum()))
    return result


def mask_at(root, segments, index):
    for segment in segments:
        if int(segment['start_frame']) <= index < int(segment['end_frame_exclusive']):
            path = root/'segments'/f'segment_{int(segment["segment_id"]):03d}'/'final_mask.png'
            value = cv2.imread(str(path), 0)
            if value is None:
                raise IOError(f'Unreadable mask: {path}')
            return value > 0
    raise ValueError(f'No segment accounts for frame {index}')


def write_masked_video(row, out, segments, masks):
    h, w = int(row['height']), int(row['width'])
    cap = cv2.VideoCapture(row['absolute_input_path'])
    writer = cv2.VideoWriter(str(out/'masked_video.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), float(row['fps']), (w, h))
    try:
        if not cap.isOpened() or not writer.isOpened():
            raise IOError('Input or masked-video writer cannot open')
        sid = 0
        for index in range(int(row['frame_count'])):
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != (h, w):
                raise IOError(f'Input decode/dimension error at frame {index}')
            while index >= segments[sid]['end_frame_exclusive']:
                sid += 1
            writer.write(frame * masks[sid][..., None])
        if cap.read()[0]:
            raise IOError('Input has more frames than the shared manifest')
    finally:
        cap.release()
        writer.release()


def process_video(row, out, method, cfg, model, device, detailed=False):
    out.mkdir(parents=True, exist_ok=True)
    (out/'run_config.yaml').write_text(yaml.safe_dump(dict(cfg, absolute_input_path=row['absolute_input_path'])))
    if row.get('metadata_error'):
        raise ValueError(row['metadata_error'])
    indices, frames, decoded = sample_video(row['absolute_input_path'], cfg['sample_frames'])
    if decoded != int(row['frame_count']):
        raise ValueError(f'Decoded {decoded} frames; shared manifest says {row["frame_count"]}')
    if any(f.shape[:2] != (int(row['height']), int(row['width'])) for f in frames):
        raise ValueError('Source dimensions differ from shared manifest')
    # Evaluation only, built once and used identically by BOTH methods. V2 never
    # receives these static/boundary maps for its geometry or candidate scoring.
    audit_evidence = boundary.build_evidence(frames, cfg)
    rois = interface_rois(frames)
    audit_dir = out/'evaluation'
    audit_dir.mkdir(exist_ok=True)
    np.savez_compressed(audit_dir/'evidence.npz', dynamic=audit_evidence['dynamic'],
                        static=audit_evidence['static'], **rois)
    del audit_evidence['per_frame']
    segments, metrics, finals, selected_all = [], [], [], []
    layouts = method_segments(method, frames, cfg)
    for sid, (start, end) in enumerate(layouts):
        field = prepare_segment(method, frames[start:end], cfg)
        sets, records, previous = [], [], None
        folder = out/'segments'/f'segment_{sid:03d}'
        folder.mkdir(parents=True, exist_ok=True)
        sam_errors = 0
        for index, frame in zip(indices[start:end], frames[start:end]):
            error = ''
            try:
                candidates, eligible = predict_candidates(model, frame, field, cfg, device)
            except Exception as exc:
                if method == 'v2':
                    raise
                candidates, eligible = [], set()
                error = f'{type(exc).__name__}: {exc}'
                sam_errors += 1
                logging.exception('Optional FastSAM failed for %s frame %s', row['video_id'], index)
            ranked, prompts = rank_candidates(method, candidates, eligible, field, frame, previous, cfg)
            usable = [r for r in ranked if r[0]['accepted']][:5]
            sets.append(usable)
            records.append(dict(frame_number=index, candidate_count=len(candidates),
                                usable_candidate_count=len(usable), fastsam_error=error))
            if usable:
                previous = usable[0][1]
            if detailed:
                d = out/'candidate_diagnostics'/f'{index:06d}'
                write_csv(d/'scores.csv', [r[0] for r in ranked])
                atomic_json(d/'prompts.json', prompts)
                for info, mask in ranked:
                    save_image(d/f'candidate_{info["candidate_id"]:03d}.png', mask.astype('uint8')*255)
            del candidates, ranked
        path = geo.temporal_path(sets, field['mask'], cfg.get('temporal_path_weight', .35))
        selected = [item[1] if item else np.zeros_like(field['mask']) for item in path]
        output = finalize_segment(method, field, selected, cfg)
        final = output['final']
        if not final.any():
            raise ValueError('Empty final mask')
        save_image(folder/'final_mask.png', final.astype('uint8')*255)
        save_image(folder/'raw_mask.png', output['raw'].astype('uint8')*255)
        save_image(folder/'base_mask.png', field['mask'].astype('uint8')*255)
        save_image(folder/'static_interface_exclusion.png', field['ui'].astype('uint8')*255)
        if method == 'v2':
            atomic_json(folder/'geometry_fit.json', field['fit'])
            save_image(folder/'dynamic_evidence_map.png', (field['dynamic']*255).astype('uint8'))
            save_image(folder/'consensus_probability_map.png', (output['probability']*255).astype('uint8'))
            temporal = [iou(m, output['raw']) for m in selected]
            fallback = output['info']['geometry_only_fallback']
            method_info = dict(geometry_family=field['fit']['family'],
                geometry_fit_fallback=field['fit']['family']=='rectangle',
                geometry_only_fallback=fallback, fastsam_used=not fallback,
                geometric_review_required=field['fit']['review_required'])
        else:
            atomic_json(folder/'boundary_summary.json', output['info'])
            arrays = {f'{stage}_{name}': values for stage in ['median', 'smoothed']
                      for name, values in field[stage].items()}
            arrays.update({f'final_{name}': value for name, value in output['curves'].items()})
            arrays.update({f'frame_{idx}_{name}': value for idx, curves in zip(indices[start:end], field['raw'])
                           for name, value in curves.items()})
            np.savez_compressed(folder/'boundary_estimates.npz', **arrays)
            for name in ['dynamic', 'static', 'combined']:
                save_image(folder/f'{name}_evidence_map.png', (field['evidence'][name]*255).astype('uint8'))
            temporal = [iou(boundary.rasterize(b, final.shape, field['ui']), output['raw']) for b in field['raw']]
            fallback = False
            method_info = dict(geometry_family='', geometry_fit_fallback=False, geometry_only_fallback=False,
                fastsam_used=output['info']['fastsam_used'],
                boundary_review_required=output['info']['review_required'])
        begin = 0 if start == 0 else (indices[start-1]+indices[start])//2+1
        finish = decoded if end == len(indices) else (indices[end-1]+indices[end])//2+1
        segment = dict(video_id=row['video_id'], segment_id=sid, start_frame=begin,
            end_frame_exclusive=finish, sampled_frames=end-start, fallback_status=fallback,
            fastsam_error_frames=sam_errors, average_temporal_iou=float(np.mean(temporal)),
            minimum_temporal_iou=min(temporal), **method_info,
            **mask_metrics(final, audit_evidence, rois))
        atomic_json(folder/'method_info.json', dict(output['info'], **method_info))
        segments.append(segment)
        finals.append(final)
        selected_all.extend(selected)
        for offset, (record, item) in enumerate(zip(records, path)):
            metrics.append(dict(record, segment_id=sid, selected_candidate_id=item[0]['candidate_id'] if item else -1,
                selected_score=item[0]['score'] if item else 0., usable_candidate=item is not None,
                native_temporal_iou=temporal[offset], **mask_metrics(final, audit_evidence, rois)))
        del field, sets, selected, output, path
    write_csv(out/'segment_summary.csv', segments)
    write_csv(out/'frame_metrics.csv', metrics)
    # Three representative frames per video, not 25 full candidate contact sheets.
    sheets = []
    for position in sorted({0, len(indices)//2, len(indices)-1}):
        index, frame = indices[position], frames[position]
        final = finals[metrics[position]['segment_id']]
        save_image(out/'representative_frames'/f'{index:06d}.png', frame)
        sheets.append(np.hstack([panel(frame, f'{row["video_id"]} frame {index}'),
            panel(overlay(frame, final), f'{method} segment {metrics[position]["segment_id"]}'),
            panel(frame*final[..., None], f'{row["view_label"]} masked')]))
    save_image(out/'qc_preview.jpg', np.vstack(sheets))
    if detailed:
        for index, frame, selected, record in zip(indices, frames, selected_all, metrics):
            final = finals[record['segment_id']]
            save_image(out/'sampled_frames'/f'{index:06d}.png', frame)
            save_image(out/'candidate_diagnostics'/f'frame_{index:06d}.png', np.hstack([
                panel(frame, f'Original {index}'), panel(overlay(frame, selected), 'Selected FastSAM'),
                panel(overlay(frame, final), f'{method} final'), panel(frame*final[..., None], 'Masked')]))
    if cfg.get('write_masked_video', True):
        write_masked_video(row, out, segments, finals)
    weights = np.array([s['end_frame_exclusive']-s['start_frame'] for s in segments], float)
    final_shifts = [1-iou(finals[a['segment_id']], finals[b['segment_id']]) for a,b in zip(metrics[:-1],metrics[1:])]
    quality = dict(video_id=row['video_id'], method=method, algorithm_version=VERSIONS[method],
        segment_count=len(segments), fallback_status=any(s['fallback_status'] for s in segments),
        fastsam_evidence_used=any(s['fastsam_used'] for s in segments),
        fastsam_error_frames=sum(s['fastsam_error_frames'] for s in segments),
        average_candidates=float(np.mean([m['candidate_count'] for m in metrics])),
        no_candidate_fraction=float(np.mean([not m['usable_candidate'] for m in metrics])),
        native_temporal_iou=float(np.mean([m['native_temporal_iou'] for m in metrics])),
        final_temporal_instability=float(np.mean(final_shifts)) if final_shifts else 0.,
        human_review_category='', detailed_diagnostics=detailed)
    for key in mask_metrics(finals[0], audit_evidence, rois):
        quality[key] = float(np.average([s[key] for s in segments], weights=weights))
    quality['low_quality'] = bool(quality['dynamic_coverage'] < .9 or quality['static_content_coverage'] < .85
                                  or quality['interface_leakage'] > 20 or quality['native_temporal_iou'] < .5)
    atomic_json(out/'quality.json', quality)
    (out/'run.log').write_text(f'{method}: {decoded} frames, {len(indices)} samples, {len(segments)} segments.\n'
        f'Optional FastSAM errors: {quality["fastsam_error_frames"]}. Semantic quality requires human review.\n')
    return quality


def verify_outputs(row, out, cfg, check_hashes=True):
    """Decode required media and inspect identity/coverage; never trust status alone."""
    try:
        q = json.loads((out/'quality.json').read_text())
        assert q['video_id'] == row['video_id'] and q['method'] == cfg['method']
        assert q['algorithm_version'] == VERSIONS[cfg['method']]
        assert (out/'run.log').read_text()
        assert yaml.safe_load((out/'run_config.yaml').read_text())['method'] == cfg['method']
        segments, fm = read_csv(out/'segment_summary.csv'), read_csv(out/'frame_metrics.csv')
        assert segments and fm and len(segments) == q['segment_count']
        assert int(segments[0]['start_frame']) == 0
        assert int(segments[-1]['end_frame_exclusive']) == int(row['frame_count'])
        for a, b in zip(segments[:-1], segments[1:]):
            assert int(a['end_frame_exclusive']) == int(b['start_frame'])
        shape = (int(row['height']), int(row['width']))
        for s in segments:
            folder = out/'segments'/f'segment_{int(s["segment_id"]):03d}'
            for name in ['final_mask', 'raw_mask', 'base_mask', 'static_interface_exclusion']:
                image = cv2.imread(str(folder/f'{name}.png'), 0)
                assert image is not None and image.shape == shape
                if name == 'final_mask':
                    assert image.any() and set(np.unique(image)) <= {0,255}
            info = json.loads((folder/'method_info.json').read_text())
            if cfg['method'] == 'v2':
                assert json.loads((folder/'geometry_fit.json').read_text())['family'] in {'sector','truncated_sector','trapezoid','rectangle'}
            else:
                assert info['geometry_fallback'] is False
                with np.load(folder/'boundary_estimates.npz') as data:
                    assert len(data['final_bottom']) == shape[1]
        with np.load(out/'evaluation/evidence.npz') as data:
            assert all(data[key].shape == shape for key in ['dynamic','static','interface','depth_scale','upper_right_ui'])
        assert cv2.imread(str(out/'qc_preview.jpg')) is not None
        for index in {int(fm[0]['frame_number']),int(fm[len(fm)//2]['frame_number']),int(fm[-1]['frame_number'])}:
            assert cv2.imread(str(out/'representative_frames'/f'{index:06d}.png')) is not None
        if cfg.get('write_masked_video', True):
            cap = cv2.VideoCapture(str(out/'masked_video.mp4'))
            try:
                assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-float(row['fps'])) < .01
                count = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    assert frame.shape[:2] == shape
                    count += 1
                assert count == int(row['frame_count'])
            finally:
                cap.release()
        if check_hashes:
            marker = json.loads((out/'completion.json').read_text())
            assert marker['config_sha256'] == cfg['config_sha256']
            assert marker['manifest_sha256'] == cfg['manifest_sha256']
            assert marker['code_sha256'] == cfg['code_sha256']
            for rel, digest in marker['files'].items():
                assert sha256(out/rel) == digest
        return True, ''
    except Exception as exc:
        return False, f'{type(exc).__name__}: {exc}'


def mark_complete(row, out, cfg):
    okay, reason = verify_outputs(row, out, cfg, check_hashes=False)
    if not okay:
        raise IOError('Output integrity failure: '+reason)
    files = {p.relative_to(out).as_posix(): sha256(p) for p in out.rglob('*')
             if p.is_file() and p.name != 'completion.json' and not p.name.endswith('.tmp')}
    atomic_json(out/'completion.json', dict(video_id=row['video_id'], files=files,
        config_sha256=cfg['config_sha256'], manifest_sha256=cfg['manifest_sha256'], code_sha256=cfg['code_sha256']))
