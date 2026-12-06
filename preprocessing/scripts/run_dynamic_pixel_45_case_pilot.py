from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from echo_fov.paths import artifacts_root, camus_root, echonet_dynamic_root, ev9v_root
from echo_fov.readers import read_camus_half_sequence, read_echonet_video, read_ev9v_clip

import importlib.util

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = artifacts_root() / 'dynamic-pilot-results'
SCRIPT_PATH = PROJECT_ROOT / 'scripts' / 'run_dynamic_pixel_pilot.py'
spec = importlib.util.spec_from_file_location('dynamic_pixel_pilot', SCRIPT_PATH)
module = importlib.util.module_from_spec(spec)
assert spec is not None and spec.loader is not None
spec.loader.exec_module(module)

_apply_dynamic_pixel_baseline = module._apply_dynamic_pixel_baseline
_draw_outline_on_original = module._draw_outline_on_original
_sample_even_frames = module._sample_even_frames
export_mask_png = module.export_mask_png

SEED = 20260922

EV9V_IMAGES_ROOT = ev9v_root() / 'Images'
EV9V_SPLIT = ev9v_root() / 'raw' / 'train_labeled.txt'
CAMUS_ROOT = camus_root() / 'database_nifti'
CAMUS_TRAIN_FILE = camus_root() / 'database_split' / 'subgroup_training.txt'
ECHONET_ROOT = echonet_dynamic_root() / 'Videos'
ECHONET_FILELIST = echonet_dynamic_root() / 'FileList.csv'

DATASET_CONFIG = {
    'ev9v': {
        'selection_count': 15,
        'field_name': 'clip_id',
    },
    'camus': {
        'selection_count': 15,
        'field_name': 'case_id',
    },
    'echonet': {
        'selection_count': 15,
        'field_name': 'video_id',
    },
}


def ensure_root_directory(output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=True)


def _load_ev9v_candidates() -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    if not EV9V_SPLIT.exists():
        raise FileNotFoundError(f'EV9V train split not found: {EV9V_SPLIT}')
    for line in EV9V_SPLIT.read_text(encoding='utf-8').splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 2:
            raise ValueError(f'Unexpected EV9V train record: {stripped!r}')
        clip_id, view_label = parts
        clip_dir = EV9V_IMAGES_ROOT / clip_id
        if clip_dir.is_dir():
            candidates.append({
                'dataset': 'EV9V',
                'clip_id': clip_id,
                'view_label': view_label,
                'split': 'TRAIN',
                'source_path': str(clip_dir),
            })
    return sorted(candidates, key=lambda item: item['clip_id'])


def _load_camus_candidates() -> list[dict[str, Any]]:
    if not CAMUS_TRAIN_FILE.exists():
        raise FileNotFoundError(f'CAMUS training patient list not found: {CAMUS_TRAIN_FILE}')
    train_patients = {
        line.strip() for line in CAMUS_TRAIN_FILE.read_text(encoding='utf-8').splitlines() if line.strip()
    }
    by_patient: dict[str, list[Path]] = {}
    for patient_id in sorted(train_patients):
        patient_dir = CAMUS_ROOT / patient_id
        if not patient_dir.exists():
            continue
        seqs: list[Path] = []
        for pattern in ('*_2CH_half_sequence.nii.gz', '*_4CH_half_sequence.nii.gz'):
            seqs.extend(sorted(patient_dir.glob(pattern)))
        seqs = [p for p in seqs if not any(token in p.name for token in ('_gt.', '_ED.', '_ES.'))]
        by_patient[patient_id] = sorted(seqs)

    candidates: list[dict[str, Any]] = []
    for patient_id in sorted(by_patient):
        seqs = by_patient[patient_id]
        for seq_path in seqs:
            seq_name = seq_path.name
            if '_2CH_' in seq_name:
                sequence_type = '2CH'
            elif '_4CH_' in seq_name:
                sequence_type = '4CH'
            else:
                sequence_type = 'unknown'
            candidates.append({
                'dataset': 'CAMUS',
                'patient_id': patient_id,
                'case_id': f'{patient_id}_{sequence_type}',
                'sequence_type': sequence_type,
                'source_path': str(seq_path),
                'split': 'TRAIN',
                'view_label': sequence_type,
            })
    return sorted(candidates, key=lambda item: (item['patient_id'], item['sequence_type'], item['source_path']))


def _load_echonet_candidates() -> list[dict[str, Any]]:
    if not ECHONET_FILELIST.exists():
        raise FileNotFoundError(f'EchoNet FileList not found: {ECHONET_FILELIST}')
    import pandas as pd
    df = pd.read_csv(ECHONET_FILELIST)
    rows = df[df['Split'].astype(str).str.upper().eq('TRAIN')].copy()
    selected: list[dict[str, Any]] = []
    for _, row in rows.iterrows():
        filename = str(row['FileName']).strip()
        if not filename:
            continue
        if not filename.lower().endswith('.avi'):
            filename = f'{filename}.avi'
        video_path = ECHONET_ROOT / filename
        if not video_path.exists():
            continue
        selected.append({
            'dataset': 'EchoNet-Dynamic',
            'video_id': filename,
            'case_id': filename,
            'source_path': str(video_path),
            'split': str(row['Split']).upper(),
            'view_label': 'unknown',
        })
    return sorted(selected, key=lambda item: item['video_id'])


def _select_cases(seed: int) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    selected: dict[str, list[dict[str, Any]]] = {}

    ev9v = _load_ev9v_candidates()
    selected['ev9v'] = rng.sample(ev9v, k=min(DATASET_CONFIG['ev9v']['selection_count'], len(ev9v)))

    camus_by_patient: dict[str, list[dict[str, Any]]] = {}
    for item in _load_camus_candidates():
        camus_by_patient.setdefault(item['patient_id'], []).append(item)
    patient_order = sorted(camus_by_patient)
    chosen_by_patient: list[dict[str, Any]] = []
    for patient_id in patient_order:
        options = sorted(camus_by_patient[patient_id], key=lambda x: (x['sequence_type'], x['source_path']))
        if options:
            chosen_by_patient.append(rng.choice(options))
    if len(chosen_by_patient) < DATASET_CONFIG['camus']['selection_count']:
        remaining = []
        used_paths = {x['source_path'] for x in chosen_by_patient}
        for item in sorted(_load_camus_candidates(), key=lambda x: (x['patient_id'], x['sequence_type'], x['source_path'])):
            if item['source_path'] not in used_paths:
                remaining.append(item)
        for item in rng.sample(remaining, k=min(DATASET_CONFIG['camus']['selection_count'] - len(chosen_by_patient), len(remaining))):
            chosen_by_patient.append(item)
    selected['camus'] = sorted(chosen_by_patient[: DATASET_CONFIG['camus']['selection_count']], key=lambda x: (x['patient_id'], x['sequence_type']))

    echonet = _load_echonet_candidates()
    selected['echonet'] = rng.sample(echonet, k=min(DATASET_CONFIG['echonet']['selection_count'], len(echonet)))
    return selected


def _write_selection_manifest(output_root: Path, selected: dict[str, list[dict[str, Any]]], seed: int) -> tuple[Path, Path]:
    manifest_rows: list[dict[str, Any]] = []
    for dataset_name, items in selected.items():
        for item in items:
            manifest_rows.append({
                'dataset': dataset_name.upper() if dataset_name != 'echonet' else 'EchoNet-Dynamic',
                'case_id': item.get('case_id') or item.get('clip_id') or item.get('video_id'),
                'source_path': item['source_path'],
                'split': item.get('split', 'TRAIN'),
                'view_or_sequence_type': item.get('view_label') or item.get('sequence_type') or item.get('video_id'),
                'patient_id': item.get('patient_id', ''),
                'clip_id': item.get('clip_id', ''),
                'video_id': item.get('video_id', ''),
            })
    csv_path = output_root / 'selection_manifest.csv'
    json_path = output_root / 'selection_manifest.json'
    with csv_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['dataset', 'case_id', 'source_path', 'split', 'view_or_sequence_type', 'patient_id', 'clip_id', 'video_id'])
        writer.writeheader()
        writer.writerows(manifest_rows)
    json_path.write_text(json.dumps({
        'random_seed': seed,
        'datasets': {dataset_name: items for dataset_name, items in selected.items()},
    }, indent=2), encoding='utf-8')
    return csv_path, json_path


def _prepare_case_output_dir(output_root: Path, dataset_name: str, case_id: str) -> Path:
    dataset_dir = output_root / dataset_name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    case_dir = dataset_dir / f'case_{case_id}'
    case_dir.mkdir(parents=True, exist_ok=False)
    return case_dir


def _case_id_for_selected(item: dict[str, Any]) -> str:
    return str(item.get('case_id') or item.get('clip_id') or item.get('video_id'))


def _normalize_to_grayscale(frames: np.ndarray, dataset: str) -> np.ndarray:
    if dataset == 'ev9v':
        return np.asarray(frames, dtype=np.float32)
    if dataset == 'camus':
        return np.asarray(np.moveaxis(frames, -1, 0), dtype=np.float32)
    if dataset == 'echonet':
        padded = np.asarray(frames, dtype=np.uint8)
        gray = np.empty((padded.shape[0], padded.shape[1], padded.shape[2]), dtype=np.float32)
        for i in range(padded.shape[0]):
            gray[i] = cv2.cvtColor(padded[i], cv2.COLOR_RGB2GRAY).astype(np.float32)
        return gray
    raise ValueError(f'Unsupported dataset: {dataset}')


def _build_case_summary(case_dir: Path, dataset_name: str, item: dict[str, Any], frame_count: int, height: int, width: int, dtype_str: str, sampled_indices: list[int], motion: np.ndarray, threshold_mask: np.ndarray, final_mask: np.ndarray, runtime_seconds: float, status: str, failure_reason: str | None = None) -> dict[str, Any]:
    summary = {
        'dataset': dataset_name,
        'case_id': _case_id_for_selected(item),
        'source_path': item['source_path'],
        'original_split': item.get('split', 'TRAIN'),
        'view_label': item.get('view_label') or item.get('sequence_type') or item.get('video_id') or '',
        'frame_count': int(frame_count),
        'height': int(height),
        'width': int(width),
        'dtype': dtype_str,
        'sampled_frame_indices': [int(v) for v in sampled_indices],
        'temporal_threshold': 12.0,
        'morphology_configuration': {
            'opening_kernel': [3, 3],
            'closing_kernel': [5, 5],
            'iterations': 1,
        },
        'final_mask_nonzero_pixel_count': int(np.count_nonzero(final_mask)),
        'final_mask_foreground_fraction': float(np.count_nonzero(final_mask) / final_mask.size) if final_mask.size else 0.0,
        'runtime_seconds': float(runtime_seconds),
        'status': status,
        'failure_reason': failure_reason or '',
    }
    (case_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def _save_review_pages(case_dir: Path, original_frames: np.ndarray, final_mask: np.ndarray, frame_indices: list[int], dataset_name: str) -> None:
    frames_dir = case_dir / 'frames'
    frames_dir.mkdir(parents=True, exist_ok=True)
    for idx in frame_indices:
        frame_dir = frames_dir / f'frame_{idx:04d}'
        frame_dir.mkdir(parents=True, exist_ok=True)
        original = np.asarray(original_frames[idx])
        if original.ndim == 2:
            base = original.astype(np.uint8)
        else:
            base = original.astype(np.uint8)
        outline = _draw_outline_on_original(base, final_mask)
        masked = base.copy()
        masked[final_mask == 0] = 0
        removed = base.copy()
        removed[final_mask == 1] = 0
        Image.fromarray(base).save(frame_dir / 'original.png')
        Image.fromarray(outline).save(frame_dir / 'outline.png')
        Image.fromarray(masked).save(frame_dir / 'masked.png')
        Image.fromarray(removed).save(frame_dir / 'removed.png')

    middle_idx = frame_indices[len(frame_indices) // 2]
    review_canvas = np.zeros((2 * original_frames.shape[1], 2 * original_frames.shape[2], 3), dtype=np.uint8)
    panels = [
        ('Original', np.asarray(original_frames[frame_indices[0]], dtype=np.uint8)),
        ('Outline', _draw_outline_on_original(np.asarray(original_frames[frame_indices[1]], dtype=np.uint8), final_mask)),
        ('Masked', np.asarray(original_frames[frame_indices[2]], dtype=np.uint8)),
        ('Removed', np.asarray(original_frames[frame_indices[2]], dtype=np.uint8)),
    ]
    # Build a proper 2x2 native-coordinate display using the same original array reference.
    panel_images: list[np.ndarray] = []
    for idx in frame_indices:
        base = np.asarray(original_frames[idx], dtype=np.uint8)
        if base.ndim == 2:
            base_rgb = cv2.cvtColor(base, cv2.COLOR_GRAY2RGB)
        else:
            base_rgb = base.copy()
        outline = _draw_outline_on_original(base_rgb, final_mask)
        masked = base_rgb.copy()
        masked[final_mask == 0] = 0
        removed = base_rgb.copy()
        removed[final_mask == 1] = 0
        panel_images.extend([base_rgb, outline, masked, removed])
    # Use the middle frame for the review panel summary to keep native geometry consistent.
    middle_base = np.asarray(original_frames[middle_idx], dtype=np.uint8)
    if middle_base.ndim == 2:
        middle_base = cv2.cvtColor(middle_base, cv2.COLOR_GRAY2RGB)
    middle_outline = _draw_outline_on_original(middle_base.copy(), final_mask)
    middle_masked = middle_base.copy(); middle_masked[final_mask == 0] = 0
    middle_removed = middle_base.copy(); middle_removed[final_mask == 1] = 0
    panel_list = [middle_base, middle_outline, middle_masked, middle_removed]
    panel_h = max(p.shape[0] for p in panel_list)
    panel_w = max(p.shape[1] for p in panel_list)
    grid = np.zeros((2 * panel_h, 2 * panel_w, 3), dtype=np.uint8)
    for idx, img in enumerate(panel_list):
        r = idx // 2
        c = idx % 2
        y0, y1 = r * panel_h, r * panel_h + img.shape[0]
        x0, x1 = c * panel_w, c * panel_w + img.shape[1]
        grid[y0:y1, x0:x1] = img
    Image.fromarray(grid).save(case_dir / 'review_4panel.png')

    html = """<!doctype html><html><head><meta charset='utf-8'><title>Review</title></head><body><h2>Dynamic Pixel Review</h2>"""
    html += """<div><img src='review_4panel.png' /></div>"""
    html += """</body></html>"""
    (case_dir / 'review.html').write_text(html, encoding='utf-8')


def _process_envelope(dataset_name: str, item: dict[str, Any], output_root: Path, smoke: bool = False) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    start_time = time.time()
    case_id = _case_id_for_selected(item)
    case_dir = _prepare_case_output_dir(output_root, dataset_name, case_id)
    source_path = Path(item['source_path'])
    if dataset_name == 'ev9v':
        frames, frame_ids, _ = read_ev9v_clip(source_path)
        original_frames = frames
        original_dtype = str(frames.dtype)
        sampled_indices = _sample_even_frames(frames.shape[0], limit=min(64, frames.shape[0]))
        freq = _apply_dynamic_pixel_baseline(frames)
        final_mask, diagnostics, motion, threshold_mask = freq
        threshold_mask_path = case_dir / 'threshold_mask.png'
        temporal_motion_path = case_dir / 'temporal_motion_map.png'
        export_mask_png(final_mask, case_dir / 'final_mask.png')
        Image.fromarray(np.clip(motion, 0, 255).astype(np.uint8)).save(temporal_motion_path)
        Image.fromarray(export_mask_png(threshold_mask.astype(bool))).save(threshold_mask_path)
        frame_indices = [0, max(0, frames.shape[0] // 2), frames.shape[0] - 1]
        _save_review_pages(case_dir, original_frames, final_mask, sorted(set(frame_indices)), dataset_name)
    elif dataset_name == 'camus':
        info = read_camus_half_sequence(source_path)
        array = np.asarray(info['array'])
        if array.ndim != 3:
            raise ValueError(f'CAMUS array ndim invalid for {source_path}: {array.shape}')
        frames = np.moveaxis(array, -1, 0)
        original_frames = frames.astype(np.float32, copy=False)
        sampled_indices = _sample_even_frames(frames.shape[0], limit=min(64, frames.shape[0]))
        final_mask, diagnostics, motion, threshold_mask = _apply_dynamic_pixel_baseline(original_frames)
        export_mask_png(final_mask, case_dir / 'final_mask.png')
        Image.fromarray(np.clip(motion, 0, 255).astype(np.uint8)).save(case_dir / 'temporal_motion_map.png')
        Image.fromarray(export_mask_png(threshold_mask.astype(bool))).save(case_dir / 'threshold_mask.png')
        frame_indices = [0, max(0, frames.shape[0] // 2), frames.shape[0] - 1]
        _save_review_pages(case_dir, original_frames, final_mask, sorted(set(frame_indices)), dataset_name)
        original_dtype = str(original_frames.dtype)
    elif dataset_name == 'echonet':
        frames = read_echonet_video(source_path)
        original_frames = np.asarray(frames, dtype=np.uint8)
        gray = np.stack([cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in original_frames], axis=0).astype(np.float32)
        sampled_indices = _sample_even_frames(gray.shape[0], limit=min(64, gray.shape[0]))
        final_mask, diagnostics, motion, threshold_mask = _apply_dynamic_pixel_baseline(gray)
        export_mask_png(final_mask, case_dir / 'final_mask.png')
        Image.fromarray(np.clip(motion, 0, 255).astype(np.uint8)).save(case_dir / 'temporal_motion_map.png')
        Image.fromarray(export_mask_png(threshold_mask.astype(bool))).save(case_dir / 'threshold_mask.png')
        frame_indices = [0, max(0, gray.shape[0] // 2), gray.shape[0] - 1]
        _save_review_pages(case_dir, original_frames, final_mask, sorted(set(frame_indices)), dataset_name)
        original_dtype = str(original_frames.dtype)
    else:
        raise ValueError(f'Unsupported dataset: {dataset_name}')

    final_mask = np.asarray(final_mask, dtype=bool)
    summary = _build_case_summary(
        case_dir,
        dataset_name,
        item,
        frame_count=int(final_mask.shape[0]) if final_mask.ndim == 1 else int(original_frames.shape[0]),
        height=int(original_frames.shape[-2]),
        width=int(original_frames.shape[-1]),
        dtype_str=original_dtype,
        sampled_indices=sampled_indices,
        motion=motion,
        threshold_mask=threshold_mask,
        final_mask=final_mask,
        runtime_seconds=time.time() - start_time,
        status='ok',
        failure_reason='',
    )
    return case_dir, summary, {'dataset': dataset_name, 'case_id': case_id}


def _run_smoke_tests(output_root: Path) -> list[dict[str, Any]]:
    by_dataset = _select_cases(SEED)
    smoke_records: list[dict[str, Any]] = []
    for dataset_name in ('ev9v', 'camus', 'echonet'):
        item = by_dataset[dataset_name][0]
        case_dir, summary, _ = _process_envelope(dataset_name, item, output_root / 'smoke', smoke=True)
        smoke_records.append({
            'dataset': dataset_name,
            'case_id': summary['case_id'],
            'source_path': summary['source_path'],
            'final_mask_path': str(case_dir / 'final_mask.png'),
            'review_panel_path': str(case_dir / 'review_4panel.png'),
            'mask_fraction': summary['final_mask_foreground_fraction'],
            'status': summary['status'],
        })
    return smoke_records


def _write_run_config(output_root: Path, seed: int, selected: dict[str, list[dict[str, Any]]]) -> Path:
    config = {
        'project_root': str(PROJECT_ROOT),
        'random_seed': seed,
        'selection_count_per_dataset': {k: len(v) for k, v in selected.items()},
        'datasets': {
            'ev9v': {'source_root': str(EV9V_IMAGES_ROOT), 'split_file': str(EV9V_SPLIT)},
            'camus': {'source_root': str(CAMUS_ROOT), 'training_file': str(CAMUS_TRAIN_FILE)},
            'echonet': {'source_root': str(ECHONET_ROOT), 'filelist': str(ECHONET_FILELIST)},
        },
        'method': {
            'threshold': 12.0,
            'max_unique_frames': 64,
            'morphology': {'opening_kernel': [3, 3], 'closing_kernel': [5, 5], 'iterations': 1},
            'keep_largest_component': True,
            'fill_enclosed_holes': True,
            'convex_hull_filling': False,
        },
    }
    config_path = output_root / 'run_config.json'
    config_path.write_text(json.dumps(config, indent=2), encoding='utf-8')
    return config_path


def _write_run_summary(output_root: Path, selected: dict[str, list[dict[str, Any]]], summaries: list[dict[str, Any]]) -> Path:
    run_summary_path = output_root / 'run_summary.csv'
    with run_summary_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            'dataset', 'case_id', 'source_path', 'split', 'view_or_sequence_type', 'frame_count', 'height', 'width', 'dtype',
            'sampled_frame_indices', 'temporal_threshold', 'morphology_configuration', 'final_mask_nonzero_pixel_count',
            'final_mask_foreground_fraction', 'runtime_seconds', 'status', 'failure_reason'
        ])
        writer.writeheader()
        for summary in summaries:
            writer.writerow({
                'dataset': summary['dataset'],
                'case_id': summary['case_id'],
                'source_path': summary['source_path'],
                'split': summary['original_split'],
                'view_or_sequence_type': summary['view_label'],
                'frame_count': summary['frame_count'],
                'height': summary['height'],
                'width': summary['width'],
                'dtype': summary['dtype'],
                'sampled_frame_indices': json.dumps(summary['sampled_frame_indices']),
                'temporal_threshold': summary['temporal_threshold'],
                'morphology_configuration': json.dumps(summary['morphology_configuration']),
                'final_mask_nonzero_pixel_count': summary['final_mask_nonzero_pixel_count'],
                'final_mask_foreground_fraction': summary['final_mask_foreground_fraction'],
                'runtime_seconds': summary['runtime_seconds'],
                'status': summary['status'],
                'failure_reason': summary['failure_reason'],
            })
    return run_summary_path


def _write_human_review(output_root: Path, summaries: list[dict[str, Any]]) -> Path:
    path = output_root / 'human_review.csv'
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            'dataset', 'case_id', 'view_or_sequence_type', 'source_path', 'mask_area_fraction', 'algorithm_status',
            'human_rating', 'failure_reason', 'reviewer_notes'
        ])
        writer.writeheader()
        for summary in summaries:
            writer.writerow({
                'dataset': summary['dataset'],
                'case_id': summary['case_id'],
                'view_or_sequence_type': summary['view_label'],
                'source_path': summary['source_path'],
                'mask_area_fraction': summary['final_mask_foreground_fraction'],
                'algorithm_status': summary['status'],
                'human_rating': '',
                'failure_reason': '',
                'reviewer_notes': '',
            })
    return path


def _full_run(output_root: Path, selected: dict[str, list[dict[str, Any]]], seed: int) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    summaries: list[dict[str, Any]] = []
    for dataset_name in ('ev9v', 'camus', 'echonet'):
        dataset_dir = output_root / dataset_name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        for item in selected[dataset_name]:
            case_id = _case_id_for_selected(item)
            case_dir = dataset_dir / f'case_{case_id}'
            if case_dir.exists():
                continue
            case_dir.mkdir(parents=True, exist_ok=False)
            case_dir2, summary, _ = _process_envelope(dataset_name, item, output_root)
            summaries.append(summary)
    return summaries, {k: {'count': len(v)} for k, v in selected.items()}


def _print_smoke_table(smoke_records: list[dict[str, Any]]) -> None:
    print('SMOKE TEST RESULTS')
    for record in smoke_records:
        print(f"dataset={record['dataset']} case_id={record['case_id']} source={record['source_path']} mask_fraction={record['mask_fraction']:.6f} final_mask_png={record['final_mask_path']} review={record['review_panel_path']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke-only', action='store_true')
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args()

    ensure_root_directory(OUTPUT_ROOT)
    run_stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run_root = OUTPUT_ROOT / f'run_{run_stamp}'
    run_root.mkdir(parents=True, exist_ok=False)

    selected = _select_cases(args.seed)
    _write_selection_manifest(run_root, selected, args.seed)
    _write_run_config(run_root, args.seed, selected)

    if args.smoke_only:
        smoke_records = _run_smoke_tests(run_root)
        _print_smoke_table(smoke_records)
        return

    summaries: list[dict[str, Any]] = []
    for dataset_name in ('ev9v', 'camus', 'echonet'):
        dataset_dir = run_root / dataset_name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        for item in selected[dataset_name]:
            case_id = _case_id_for_selected(item)
            case_dir = dataset_dir / f'case_{case_id}'
            if case_dir.exists():
                continue
            _, summary, _ = _process_envelope(dataset_name, item, run_root)
            summaries.append(summary)

    _write_run_summary(run_root, selected, summaries)
    _write_human_review(run_root, summaries)
    print(f'OUTPUT_ROOT={run_root}')
    print(f'SEED={args.seed}')
    for dataset_name in ('ev9v', 'camus', 'echonet'):
        print(f"{dataset_name}: selected={len(selected[dataset_name])} summaries={sum(1 for s in summaries if s['dataset'] == dataset_name)}")


if __name__ == '__main__':
    main()
