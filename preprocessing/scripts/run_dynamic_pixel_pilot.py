from __future__ import annotations

import csv
import json
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from echo_fov.paths import artifacts_root, ev9v_root
from echo_fov.readers import read_ev9v_clip


# The manifest names the recordings of the pilot: {"datasets": {"EV9V": {"selected": [{"clip_id": ..., "view_label": ...}]}}}.
# It is not part of the repository (it holds recording names); write your own to this path.
MANIFEST_PATH = artifacts_root() / 'manifests' / 'dev_manifest.json'
IMAGES_ROOT = ev9v_root() / 'Images'
RUN_ROOT = artifacts_root() / 'dynamic_pixel_pilot'

SETTINGS = {
    'pilot_name': 'dynamic_pixel_ev9v_pilot',
    'dataset': 'EV9V',
    'source_root': str(IMAGES_ROOT),
    'manifest_path': str(MANIFEST_PATH),
    'selected_case_count': 10,
    'max_unique_frames': 64,
    'threshold': 12.0,
    'threshold_scale': '0-255 grayscale float',
    'morphology': {
        'opening_kernel': [3, 3],
        'closing_kernel': [5, 5],
        'iterations': 1,
    },
    'keep_largest_component': True,
    'fill_enclosed_holes': True,
    'convex_hull_filling': False,
    'notes': [
        'Sample up to 64 evenly spaced frames per clip from the verified manifest entries.',
        'Compute temporal max-minus-min on a grayscale float copy in the native 0-255 intensity scale.',
        'Threshold at 12 on the documented 0-255 scale before morphology and largest-component cleanup.',
        'Apply the final mask to the original frame pixels, not a pre-zeroed motion map.',
        'No manual reference mask is used as an algorithm input and no Dice/IoU is computed.',
    ],
}


def _choose_cases(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    items = manifest['datasets']['EV9V']['selected']
    ordered: list[dict[str, Any]] = []
    seen_labels: set[str] = set()
    for item in items:
        label = item['view_label']
        if label not in seen_labels:
            ordered.append(item)
            seen_labels.add(label)
    if len(ordered) < SETTINGS['selected_case_count']:
        for item in items:
            if item not in ordered:
                ordered.append(item)
    selected = ordered[: SETTINGS['selected_case_count']]
    return selected


def _sample_even_frames(frame_count: int, limit: int = 64) -> list[int]:
    if frame_count <= 0:
        raise ValueError('Frame count must be positive.')
    max_frames = min(limit, frame_count)
    if max_frames == 1:
        return [0]
    return sorted({int(round(i * (frame_count - 1) / (max_frames - 1))) for i in range(max_frames)})


def _fill_holes(binary_mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(binary_mask, dtype=np.uint8)
    h, w = mask.shape
    if h == 0 or w == 0:
        return mask.astype(bool)
    inv = np.zeros((h + 2, w + 2), np.uint8)
    flood = mask.copy()
    cv2.floodFill(flood, inv, (0, 0), 255)
    flood_inv = cv2.bitwise_not(flood)
    filled = mask | flood_inv
    return filled.astype(bool)


def export_mask_png(mask: np.ndarray, output_path: str | Path | None = None) -> np.ndarray:
    bool_mask = np.asarray(mask, dtype=bool)
    if bool_mask.ndim != 2:
        raise ValueError(f'Expected a 2D boolean mask but got shape {bool_mask.shape}.')
    png = np.where(bool_mask, 255, 0).astype(np.uint8)
    if output_path is not None:
        _save_png(Path(output_path), png)
    return png


def _apply_dynamic_pixel_baseline(frames: np.ndarray) -> tuple[np.ndarray, dict[str, Any], np.ndarray, np.ndarray]:
    if frames.ndim != 3:
        raise ValueError(f'Expected a 3D grayscale frame stack but got {frames.shape}.')
    frame_count = frames.shape[0]
    sample_indices = _sample_even_frames(frame_count, limit=SETTINGS['max_unique_frames'])
    sampled = frames[sample_indices]
    sampled_float = np.clip(sampled.astype(np.float32), 0.0, 255.0)
    motion = np.max(sampled_float, axis=0) - np.min(sampled_float, axis=0)
    raw = motion > SETTINGS['threshold']
    if raw.sum() == 0:
        raise ValueError('Dynamic-pixel mask was empty after thresholding; no supported foreground was detected.')

    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, tuple(SETTINGS['morphology']['opening_kernel']))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, tuple(SETTINGS['morphology']['closing_kernel']))
    cleaned = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN, open_kernel, iterations=SETTINGS['morphology']['iterations'])
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_kernel, iterations=SETTINGS['morphology']['iterations'])

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    if num_labels <= 1:
        raise ValueError('Dynamic-pixel mask became empty after morphology and connected-component filtering.')
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    largest_mask = (labels == largest_label).astype(bool)
    if largest_mask.sum() == 0:
        raise ValueError('Largest connected component was empty after postprocessing.')
    if SETTINGS['fill_enclosed_holes']:
        largest_mask = _fill_holes(largest_mask)
    final_mask = largest_mask.astype(bool)
    if final_mask.sum() == 0:
        raise ValueError('Final dynamic-pixel mask was empty after hole filling.')

    diagnostics = {
        'sampled_indices': [int(v) for v in sample_indices],
        'sample_count': len(sample_indices),
        'motion_shape': [int(v) for v in motion.shape],
        'raw_foreground_pixels': int(raw.sum()),
        'post_open_pixels': int(cleaned.sum()),
        'largest_component_pixels': int(largest_mask.sum()),
        'final_mask_pixels': int(final_mask.sum()),
        'motion_min': float(np.min(motion)),
        'motion_max': float(np.max(motion)),
        'motion_mean': float(np.mean(motion)),
        'threshold': float(SETTINGS['threshold']),
        'dataset': 'EV9V',
        'frame_count': int(frames.shape[0]),
    }
    return final_mask, diagnostics, motion, raw


def _save_png(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def _draw_outline_on_original(original: np.ndarray, mask: np.ndarray, color: tuple[int, int, int] = (0, 0, 255)) -> np.ndarray:
    base = original.copy()
    if base.ndim == 2:
        base = cv2.cvtColor(base.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    else:
        base = base.astype(np.uint8).copy()
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        cv2.drawContours(base, contours, -1, color, thickness=2)
    return base


def _make_review_4panel(original: np.ndarray, mask: np.ndarray) -> np.ndarray:
    orig = np.asarray(original, dtype=np.uint8)
    if orig.ndim == 2:
        orig_rgb = cv2.cvtColor(orig, cv2.COLOR_GRAY2RGB)
    else:
        orig_rgb = orig.astype(np.uint8).copy()
    outline = _draw_outline_on_original(orig_rgb, mask)
    masked = orig_rgb.copy()
    masked[mask == 0] = 0
    removed = orig_rgb.copy()
    removed[mask == 1] = 0
    panels = [
        (orig_rgb, 'Original'),
        (outline, 'Mask outline'),
        (masked, 'Masked result'),
        (removed, 'Removed pixels'),
    ]
    panel_h = max(p.shape[0] for p, _ in panels)
    panel_w = max(p.shape[1] for p, _ in panels)
    grid = np.zeros((2 * panel_h, 2 * panel_w, 3), dtype=np.uint8)
    for idx, (img, _) in enumerate(panels):
        r = idx // 2
        c = idx % 2
        y0, y1 = r * panel_h, r * panel_h + img.shape[0]
        x0, x1 = c * panel_w, c * panel_w + img.shape[1]
        grid[y0:y1, x0:x1] = img
    return grid


def _write_case_review(case_dir: Path, case_id: str, clip_dir: Path, frames: np.ndarray, mask: np.ndarray, diagnostics: dict[str, Any], motion: np.ndarray | None = None, threshold_mask: np.ndarray | None = None) -> dict[str, Any]:
    frame_indices = [0, max(0, frames.shape[0] // 2), frames.shape[0] - 1]
    frame_indices = sorted(set(frame_indices))
    preview_dir = case_dir / 'frames'
    preview_dir.mkdir(parents=True, exist_ok=True)

    if motion is not None:
        _save_png(case_dir / 'temporal_motion_map.png', np.clip(motion, 0, 255).astype(np.uint8))
    if threshold_mask is not None:
        _save_png(case_dir / 'threshold_mask.png', export_mask_png(threshold_mask.astype(bool)))
    _save_png(case_dir / 'final_mask.png', export_mask_png(mask))

    middle_idx = max(0, frames.shape[0] // 2)
    review_image = _make_review_4panel(frames[middle_idx], mask)
    _save_png(case_dir / 'review_4panel.png', review_image)

    metadata: dict[str, Any] = {
        'case_id': case_id,
        'clip_dir': str(clip_dir),
        'frame_count': int(frames.shape[0]),
        'frame_indices': [int(v) for v in frame_indices],
        'mask_shape': [int(v) for v in mask.shape],
        'mask_pixels': int(mask.sum()),
        'diagnostics': diagnostics,
        'review_status': 'pending_human_review',
    }

    for frame_index in frame_indices:
        original = frames[frame_index].astype(np.uint8)
        frame_dir = preview_dir / f'frame_{frame_index:04d}'
        frame_dir.mkdir(parents=True, exist_ok=True)

        outline = _draw_outline_on_original(original, mask)
        masked = original.copy()
        masked[mask == 0] = 0
        removed = original.copy()
        removed[mask == True] = 0

        _save_png(frame_dir / 'original.png', original)
        _save_png(frame_dir / 'outline.png', outline)
        _save_png(frame_dir / 'masked.png', masked)
        _save_png(frame_dir / 'removed.png', removed)

        metadata.setdefault('frame_details', {})[str(frame_index)] = {
            'source_frame_name': f'{frame_index}.jpg',
            'review_status': 'pending_human_review',
            'mask_pixels': int(mask.sum()),
            'notes': '',
        }

    case_summary = case_dir / 'summary.json'
    case_summary.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return metadata


def _write_html_overview(run_root: Path, selected_cases: list[dict[str, Any]], case_dirs: dict[str, Path]) -> None:
    rows = []
    for item in selected_cases:
        case_id = item['clip_id']
        case_dir = case_dirs[case_id]
        rows.append(
            f"<tr><td>{case_id}</td><td>{item['view_label']}</td><td>{case_dir.name}</td><td><a href='file://{case_dir / 'review.html'}'>open</a></td></tr>"
        )
    overview = f"""<!doctype html>
<html>
  <head><meta charset='utf-8'><title>Dynamic Pixel Pilot Overview</title></head>
  <body>
    <h2>Dynamic Pixel Pilot Overview</h2>
    <p>Generated at {datetime.now(timezone.utc).isoformat()}</p>
    <table border='1' cellpadding='6'>
      <tr><th>clip_id</th><th>view_label</th><th>run_dir</th><th>review</th></tr>
      {''.join(rows)}
    </table>
  </body>
</html>
"""
    (run_root / 'index.html').write_text(overview, encoding='utf-8')


def _write_case_html(case_dir: Path, case_id: str, frame_indices: list[int]) -> None:
    options = []
    for idx in frame_indices:
        options.append(f"{{ name: 'frame_{idx:04d}', label: 'frame {idx}', original: 'frames/frame_{idx:04d}/original.png', outline: 'frames/frame_{idx:04d}/outline.png', masked: 'frames/frame_{idx:04d}/masked.png', removed: 'frames/frame_{idx:04d}/removed.png' }}")
    html = f"""<!doctype html>
<html>
  <head>
    <meta charset='utf-8'>
    <title>{case_id} review</title>
    <style>
      body {{ font-family: sans-serif; margin: 24px; }}
      .grid {{ display: grid; grid-template-columns: repeat(2, minmax(220px, 1fr)); gap: 18px; }}
      img {{ max-width: 100%; border: 1px solid #ccc; }}
      .panel {{ border: 1px solid #ddd; padding: 12px; }}
      label {{ display: block; margin-bottom: 8px; }}
    </style>
  </head>
  <body>
    <h2>{case_id}</h2>
    <label>Frame index: <input id='slider' type='range' min='0' max='{len(frame_indices)-1}' value='1' /></label>
    <div id='label'></div>
    <div class='grid'>
      <div class='panel'><h3>1. Original</h3><img id='original' /></div>
      <div class='panel'><h3>2. Mask outline on original</h3><img id='outline' /></div>
      <div class='panel'><h3>3. Masked result</h3><img id='masked' /></div>
      <div class='panel'><h3>4. Removed pixels</h3><img id='removed' /></div>
    </div>
    <script>
      const frames = [{', '.join(options)}];
      const slider = document.getElementById('slider');
      const label = document.getElementById('label');
      const original = document.getElementById('original');
      const outline = document.getElementById('outline');
      const masked = document.getElementById('masked');
      const removed = document.getElementById('removed');
      function render() {{
        const idx = Number(slider.value);
        const frame = frames[idx];
        label.textContent = frame.label;
        original.src = frame.original;
        outline.src = frame.outline;
        masked.src = frame.masked;
        removed.src = frame.removed;
      }}
      slider.addEventListener('input', render);
      render();
    </script>
  </body>
</html>
"""
    (case_dir / 'review.html').write_text(html, encoding='utf-8')


def _write_blank_review_table(run_root: Path, selected_cases: list[dict[str, Any]]) -> None:
    path = run_root / 'human_review_blank.csv'
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['case_id', 'view_label', 'frame_index', 'phase', 'manual_result', 'reviewer_note', 'status'])
        for item in selected_cases:
            for phase in ['early', 'middle', 'late']:
                writer.writerow([item['clip_id'], item['view_label'], '', phase, '', '', ''])


def _write_case_review_csv(run_root: Path, selected_cases: list[dict[str, Any]], case_summary: list[dict[str, Any]]) -> None:
    records = []
    by_case = {entry['clip_id']: entry for entry in case_summary}
    for item in selected_cases:
        clip_id = item['clip_id']
        summary = by_case[clip_id]
        records.append({
            'case_id': clip_id,
            'verified_view_family': item['view_label'],
            'source_clip': clip_id,
            'final_mask_area_fraction': summary['final_mask_area_fraction'],
            'status': '',
            'failure_reason': '',
            'reviewer_notes': '',
        })
    path = run_root / 'human_review_cases.csv'
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=['case_id', 'verified_view_family', 'source_clip', 'final_mask_area_fraction', 'status', 'failure_reason', 'reviewer_notes']
        )
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    if not MANIFEST_PATH.is_file():
        raise SystemExit(f'No manifest at {MANIFEST_PATH}: see the comment at the top of this script for its form.')
    manifest = json.loads(MANIFEST_PATH.read_text(encoding='utf-8'))
    selected = _choose_cases(manifest)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run_root = RUN_ROOT / f'run_{run_id}'
    run_root.mkdir(parents=True, exist_ok=False)

    settings_path = run_root / 'settings.json'
    settings_path.write_text(json.dumps(SETTINGS, indent=2), encoding='utf-8')

    selected_payload = {
        'source_manifest': str(MANIFEST_PATH),
        'selected_case_count': len(selected),
        'cases': selected,
    }
    (run_root / 'selected_cases.json').write_text(json.dumps(selected_payload, indent=2), encoding='utf-8')
    _write_blank_review_table(run_root, selected)

    case_dirs: dict[str, Path] = {}
    case_summary: list[dict[str, Any]] = []
    for item in selected:
        clip_id = item['clip_id']
        clip_dir = IMAGES_ROOT / clip_id
        frames, _, _ = read_ev9v_clip(clip_dir)
        final_mask, diagnostics, motion, threshold_mask = _apply_dynamic_pixel_baseline(frames)
        case_dir = run_root / f'case_{clip_id}'
        case_dir.mkdir(parents=True, exist_ok=False)
        case_dirs[clip_id] = case_dir
        result = _write_case_review(case_dir, clip_id, clip_dir, frames, final_mask, diagnostics, motion, threshold_mask)
        frame_indices = [0, max(0, frames.shape[0] // 2), frames.shape[0] - 1]
        _write_case_html(case_dir, clip_id, sorted(set(frame_indices)))
        area_fraction = float(final_mask.sum() / final_mask.size)
        case_summary.append({
            'clip_id': clip_id,
            'view_label': item['view_label'],
            'frame_count': int(frames.shape[0]),
            'native_shape': [int(frames.shape[1]), int(frames.shape[2])],
            'mask_pixels': int(final_mask.sum()),
            'final_mask_area_fraction': area_fraction,
            'selected_indices': diagnostics['sampled_indices'],
            'case_dir': str(case_dir),
            'review_status': 'pending_human_review',
        })

    _write_case_review_csv(run_root, selected, case_summary)
    (run_root / 'pilot_summary.json').write_text(json.dumps({
        'settings': SETTINGS,
        'selected_cases': case_summary,
    }, indent=2), encoding='utf-8')
    _write_html_overview(run_root, selected, case_dirs)

    print(f'run_root={run_root}')
    for entry in case_summary:
        print(f"clip_id={entry['clip_id']} view_label={entry['view_label']} frame_count={entry['frame_count']} native_shape={tuple(entry['native_shape'])} mask_pixels={entry['mask_pixels']}")


if __name__ == '__main__':
    main()
