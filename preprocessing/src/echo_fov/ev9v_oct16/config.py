"""Strict configuration loading; paths are relative to repository root."""
import hashlib
import json
from pathlib import Path
import yaml
from .models import digest


def load_config(path):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text())
    root = path.parent.parent
    for key in ('input_root', 'output_root', 'review_root', 'checkpoint'):
        p = Path(cfg[key]).expanduser()
        cfg[key] = str(p.resolve() if p.is_absolute() else (root/p).resolve())
    if cfg['sample_size'] != 30 or cfg['sampling_method'] != 'equally_spaced':
        raise ValueError('This production protocol requires equally_spaced, sample_size=30')
    if cfg['dynamic_threshold'] != 12:
        raise ValueError('Frozen V2 threshold must remain 12')
    if cfg['output_size'] != 224 or cfg['batch_size'] < 1:
        raise ValueError('Require output_size=224 and batch_size >= 1')
    for key,value in [('interpolation_down','INTER_AREA'),('interpolation_up','INTER_LINEAR'),('interpolation_mask','INTER_NEAREST')]:
        if cfg[key] != value: raise ValueError(f'{key} must be {value}')
    if cfg['link_mode'] not in {'auto','hardlink','symlink','copy'}:
        raise ValueError('Invalid link_mode')
    if cfg['qc_output_level'] not in {'lightweight','debug'}:
        raise ValueError('Invalid qc_output_level')
    if cfg['temporal_top_k']<1 or cfg['boundary_refinement_width']<1:
        raise ValueError('Invalid temporal/boundary settings')
    if cfg['output_codec'] not in {'libx264','libx264rgb'}:
        raise ValueError('Use a CRF-compatible H.264 encoder (libx264 recommended)')
    roots = [Path(cfg[k]) for k in ('input_root', 'output_root', 'review_root')]
    if any(a == b or a in b.parents or b in a.parents for i,a in enumerate(roots) for b in roots[i+1:]):
        raise ValueError('Input, processed, and review roots must be separate non-nested directories')
    # Source-only hashes: neither importing inference nor opening dataset media.
    sources = sorted(Path(__file__).parent.glob('*.py')) + [root/'src/echo_fov/fastsam_geometry.py',root/'src/echo_fov/dynamic_pixels.py']
    cfg['source_sha256'] = {str(p.relative_to(root)):digest(p) for p in sources}
    cfg['config_sha256'] = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    return cfg


def v2_config(cfg):
    return dict(min_area=cfg['candidate_hard_gates']['min_area'],
                max_area=cfg['candidate_hard_gates']['max_area'],
                candidate_threshold=cfg['candidate_hard_gates']['min_score'],
                max_far_outside_fraction=cfg['candidate_hard_gates']['max_far_outside'],
                boundary_band_px=cfg['boundary_refinement_width'],
                consensus_threshold=cfg['consensus_threshold'])
