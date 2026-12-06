"""Readback validation and dataset-wide explicit status summaries."""
import json
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from .crop import validate_crop
from .manifest import write_rows
from .models import digest
from .render import verify_video
from .review import truth


def analysis_path(row,cfg):
    return Path(cfg['output_root'])/'metadata'/f"{row['video_id']}.json"


def load_analysis(row,cfg):
    meta=json.loads(analysis_path(row,cfg).read_text())
    if meta['video_id']!=row['video_id'] or meta['config_sha256']!=cfg['config_sha256']:
        raise ValueError('Analysis identity/config mismatch')
    if meta['input_size']!=Path(row['input_path']).stat().st_size or meta['input_mtime_ns']!=Path(row['input_path']).stat().st_mtime_ns:
        raise ValueError('Input changed since analysis')
    for name,sha in meta['artifacts'].items():
        path=Path(cfg['output_root'])/name
        if digest(path)!=sha: raise IOError('Analysis artifact mismatch: '+name)
        if path.suffix.lower() in {'.png','.jpg'} and cv2.imread(str(path),cv2.IMREAD_UNCHANGED) is None:
            raise IOError('Unreadable image: '+name)
    masks=[]; previous=0
    for segment in meta['segments']:
        if segment['start_frame']!=previous or segment['end_frame_exclusive']<=previous:
            raise ValueError('Segment gap/overlap')
        previous=segment['end_frame_exclusive']
        image=cv2.imread(segment['mask_path'],0)
        if image is None or image.shape!=(int(row['height']),int(row['width'])) or not image.any() or not set(np.unique(image))<={0,255}:
            raise ValueError('Invalid binary final mask')
        masks.append(image>0)
    if previous!=int(row['frame_count']): raise ValueError('Segments do not cover full video')
    validate_crop(meta['crop'],masks[0].shape)
    union=np.logical_or.reduce(masks)
    y,x=np.nonzero(union)
    crop=meta['crop']
    if crop['crop_left']>int(x.min()) or crop['crop_right']<=int(x.max()) or crop['crop_top']>int(y.min()) or crop['crop_bottom']<=int(y.max()):
        raise ValueError('Crop clips accepted segment masks')
    if meta['review_required']:
        review_root=Path(cfg['review_root'])
        if cv2.imread(str(review_root/'qc'/f"{row['video_id']}.jpg")) is None:
            raise IOError('Review QC missing or unreadable')
        review_meta=json.loads((review_root/'metadata'/f"{row['video_id']}.json").read_text())
        if review_meta.get('config_sha256')!=meta['config_sha256']:
            raise ValueError('Review metadata does not match analysis')
    return meta,masks


def analysis_valid(row,cfg):
    try: load_analysis(row,cfg); return True
    except (OSError,ValueError,KeyError,TypeError,IndexError): return False


def audit_row(row,cfg):
    if row['analysis_status']!='complete' or row['render_status']!='complete':
        raise ValueError('Upstream stage incomplete: '+row['analysis_status']+'/'+row['render_status'])
    load_analysis(row,cfg)
    result=verify_video(row['output_path'],row,cfg)
    if truth(row['review_required']):
        rel=Path(row['output_path']).relative_to(Path(cfg['output_root'])/'videos')
        link=Path(cfg['review_root'])/'videos'/rel
        if not link.is_file() or digest(link)!=digest(row['output_path']):
            raise IOError('Missing or stale review video reference')
        for sub,suffix in [('qc','.jpg'),('metadata','.json')]:
            p=Path(cfg['review_root'])/sub/(row['video_id']+suffix)
            if suffix=='.jpg' and cv2.imread(str(p)) is None: raise IOError('Missing review QC')
            if suffix=='.json': json.loads(p.read_text())
    return result


def summaries(rows,cfg):
    base=Path(cfg['output_root'])/'manifests'
    write_rows(base/'ev9v_oct16_summary.csv',rows)
    failures=[r for r in rows if any(r[k] in {'failed','blocked'} for k in ('analysis_status','render_status','audit_status'))]
    write_rows(base/'ev9v_oct16_failures.csv',failures)
    counts=Counter(r['selected_geometry'] or 'unknown' for r in rows)
    counts.update({'analysis failure':sum(r['analysis_status']=='failed' for r in rows),
                   'render failure':sum(r['render_status']=='failed' for r in rows),
                   'review required':sum(truth(r['review_required']) for r in rows)})
    write_rows(base/'ev9v_oct16_shape_summary.csv',
               [dict(category=k,count=counts[k]) for k in ['sector','truncated_sector','trapezoid','rectangle','square','unknown','analysis failure','render failure','review required']],
               ['category','count'])
    if len(rows)!=cfg['expected_video_count']:
        return f"Dataset count {len(rows)} differs from expected {cfg['expected_video_count']}"
    if any(r['audit_status']!='complete' for r in rows):
        return 'Dataset audit incomplete: inspect explicit row statuses'
    return ''
