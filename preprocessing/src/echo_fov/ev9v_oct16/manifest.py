"""Recursive discovery, frozen identities/samples, mutable stage statuses."""
import csv
import hashlib
import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path
from .models import atomic_json
from .sampling import sample_indices

FIELDS = '''video_id input_path relative_input_path filename view_label width height fps frame_count duration_seconds file_size_bytes input_mtime_ns sample_count sampled_frame_indices analysis_status render_status audit_status selected_geometry geometry_score second_best_geometry second_best_score geometry_score_margin regular_fan nonregular_shape review_required review_reason number_of_segments final_mask_path crop_center_x crop_center_y crop_size_original_pixels crop_top crop_left crop_bottom crop_right pad_top pad_bottom pad_left pad_right output_path fallback_source warning_message analysis_time_seconds render_time_seconds'''.split()
IMMUTABLE = 'video_id input_path relative_input_path view_label width height fps frame_count duration_seconds file_size_bytes input_mtime_ns sample_count sampled_frame_indices output_path'.split()


def manifest_path(cfg):
    return Path(cfg['output_root'])/'manifests/ev9v_oct16_manifest.csv'


def write_rows(path, rows, fields=FIELDS):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    with temp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def identity(rows):
    return hashlib.sha256(json.dumps([{k:r[k] for k in IMMUTABLE} for r in rows], sort_keys=True).encode()).hexdigest()


def load_rows(cfg):
    path = manifest_path(cfg)
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    frozen = json.loads(path.with_suffix('.frozen.json').read_text())
    if identity(rows) != frozen['identity_sha256']:
        raise ValueError('Frozen manifest identities or sampling changed')
    for key in ('video_id', 'output_path', 'relative_input_path'):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError('Manifest collision: '+key)
    for r in rows:
        rel = Path(r['relative_input_path'])
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError('Unsafe relative path')
        if Path(cfg['output_root'])/'videos' not in Path(r['output_path']).parents:
            raise ValueError('Output escapes configured videos root')
        for stage in ('analysis_status','render_status','audit_status'):
            if r[stage] not in {'pending','running','complete','failed','blocked'}:
                raise ValueError('Undocumented manifest status: '+stage)
        if r['sampled_frame_indices']:
            indices=json.loads(r['sampled_frame_indices'])
            if indices!=sample_indices(int(r['frame_count'])) or len(indices)!=int(r['sample_count']):
                raise ValueError('Manifest does not follow fixed sampling protocol')
    return rows


def view_labels(root):
    """Match the existing EV9V labeled-text convention; detect conflicting labels."""
    labels = {}
    paths = set((root/'raw').glob('*labeled.txt')) | set((root.parent/'raw').glob('*labeled.txt'))
    for path in sorted(paths):
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2:
                key = Path(parts[0]).stem
                labels.setdefault(key,set()).add(parts[1])
    return labels


def probe(path, executable='ffprobe'):
    # Packet/container metadata only; no -count_frames and no decoded frames.
    result = subprocess.run([executable,'-v','error','-select_streams','v:0',
        '-show_entries','stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,duration:format=duration',
        '-of','json',str(path)], capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)
    s = data['streams'][0]
    fps = float(Fraction(s['avg_frame_rate']))
    if not fps > 0:
        raise ValueError('Invalid FPS')
    # Never invent frame counts by rounding duration*fps.
    count = int(s['nb_frames'])
    duration = float(s.get('duration', data.get('format',{}).get('duration', count/fps)))
    if count < 1 or int(s['width']) < 1 or int(s['height']) < 1:
        raise ValueError('Invalid video metadata')
    if abs(duration-count/fps) > max(1/fps, .02):
        raise ValueError('Non-CFR or inconsistent duration; explicit review required')
    return dict(width=int(s['width']),height=int(s['height']),fps=fps,
                frame_count=count,duration_seconds=duration)


def discover(cfg):
    path = manifest_path(cfg)
    if path.exists() or path.with_suffix('.frozen.json').exists():
        raise FileExistsError('Manifest is frozen; use a new output root to rediscover')
    root = Path(cfg['input_root'])
    if not root.is_dir():
        raise FileNotFoundError(root)
    labels = view_labels(root)
    rows = []
    for p in sorted(root.rglob('*')):
        if not p.is_file() or p.suffix.lower() not in {'.mp4','.avi','.mov','.mkv'}:
            continue
        relative = p.relative_to(root)
        vid = hashlib.sha256(relative.as_posix().encode()).hexdigest()[:20]
        row = dict.fromkeys(FIELDS, '')
        row.update(video_id=vid,input_path=str(p.absolute()),relative_input_path=relative.as_posix(),
                   filename=p.name,view_label='',analysis_status='pending',
                   render_status='pending',audit_status='pending',review_required=False,
                   output_path=str(Path(cfg['output_root'])/'videos'/relative.parent/f'{p.stem}__{vid}.mp4'))
        known = labels.get(p.stem,set())
        if len(known)==1: row['view_label']=next(iter(known))
        elif len(known)>1: row['warning_message']='Conflicting source view labels: '+','.join(sorted(known))
        elif p.parent.name.upper() in {'PLAX','PLHLA','A4C','A5C','A2C','SC4C','PASA','PMPALA','PMVLSA','PPMLSA','PMASA'}:
            row['view_label']=p.parent.name.upper()
        try:
            stat=p.stat()
            row['file_size_bytes'] = stat.st_size
            row['input_mtime_ns'] = stat.st_mtime_ns
            row.update(probe(p,cfg['ffprobe']))
            indices = sample_indices(row['frame_count'])
            row.update(sample_count=len(indices), sampled_frame_indices=json.dumps(indices))
        except Exception as exc:
            row.update(analysis_status='failed',render_status='blocked',review_required=True,
                       selected_geometry='unknown',review_reason='ANALYSIS_FAILURE',
                       warning_message=f'METADATA_FAILURE: {type(exc).__name__}: {exc}')
        rows.append(row)
    if not rows:
        raise ValueError('No videos discovered')
    # Persist exact string representation used by CSV before hashing.
    rows = [{k:str(v) for k,v in r.items()} for r in rows]
    write_rows(path,rows)
    atomic_json(path.with_suffix('.frozen.json'), dict(identity_sha256=identity(rows),count=len(rows),
                expected_count=cfg['expected_video_count'],config_sha256=cfg['config_sha256']))
    return rows
