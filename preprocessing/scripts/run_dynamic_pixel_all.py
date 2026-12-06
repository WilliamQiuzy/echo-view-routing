"""Process every EV9V folder and produce reproducible, heuristic extraction QA."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import html
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import cv2
import numpy as np
from PIL import Image
from echo_fov.paths import ev9v_root
from echo_fov.readers import read_ev9v_clip
from echo_fov.dynamic_pixels import build_dynamic_mask, assess_quality, export_mask_png, apply_mask


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def resume_or_process(source, root):
    summary_path = root / 'clips' / source.name / 'summary.json'
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        required = ['masked_frames.npz', 'final_mask.png', 'review.html', 'qa_overlay.png',
                    'review_early.png', 'review_middle.png', 'review_late.png',
                    'temporal_motion_map.png', 'threshold_mask.png', 'cleaned_mask.png',
                    'largest_component_mask.png', 'qa_candidate_region.png',
                    'qa_missing_low_motion.png', 'qa_missing_dark.png', 'qa_missing_active.png']
        if (summary.get('status') == 'success' and summary.get('source_path') == str(source)
                and all((summary_path.parent / name).is_file() for name in required)):
            return summary
    return process(source, root)


def process(source, root):
    out = root / 'clips' / source.name
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(clip_id=source.name, source_path=str(source))
    try:
        frames, ids, names, metadata = read_ev9v_clip(source, include_metadata=True)
        # Reader decodes JPEG to grayscale without numerical normalization.
        mask, diagnostics, stages = build_dynamic_mask(frames, intensity_scale='0-255')
        summary.update(diagnostics, reader_metadata=metadata, source_frame_names=names, source_frame_ids=ids)
        for name, array in stages.items():
            if name == 'temporal_motion_map':
                Image.fromarray(array.astype(np.uint8)).save(out / (name + '.png'))
            else:
                export_mask_png(array, out / (name + '.png'))
        if mask is None:
            summary.update(review_status='extraction_failure', review_reasons=summary['failure_reason'])
        else:
            qa, regions = assess_quality(frames, stages['temporal_motion_map'], mask)
            summary.update(qa)
            for name, array in regions.items():
                export_mask_png(array, out / (name + '.png'))
            # Preserve original decoded color channels for application, not the grayscale motion copy.
            originals = []
            for name in names:
                with Image.open(source / name) as im:
                    originals.append(np.array(im))
            originals = np.stack(originals)
            masked = apply_mask(originals, mask)
            np.savez_compressed(out / 'masked_frames.npz', frames=masked, frame_ids=np.asarray(ids), frame_names=np.asarray(names))
            summary['masked_dtype'] = str(masked.dtype)
            summary['masked_shape'] = list(masked.shape)
            reviews = []
            for phase, index in [('early', 0), ('middle', len(frames)//2), ('late', len(frames)-1)]:
                orig = originals[index]
                rgb = np.repeat(orig[..., None], 3, axis=2) if orig.ndim == 2 else orig.copy()
                outline = rgb.copy()
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(outline, contours, -1, (0,255,0), 1)
                kept = rgb.copy(); kept[~mask] = 0
                removed = rgb.copy(); removed[mask] = 0
                panel = np.concatenate([np.concatenate([rgb, outline], axis=1), np.concatenate([kept, removed], axis=1)], axis=0)
                Image.fromarray(panel).save(out / f'review_{phase}.png')
                reviews.append(f'<h2>{phase}: {html.escape(names[index])}</h2><img src="review_{phase}.png">')
            overlay = np.repeat(frames[len(frames)//2, ..., None].astype(np.uint8),3,axis=2)
            overlay[regions['qa_missing_low_motion']] = (255,180,0)
            overlay[regions['qa_missing_dark']] = (255,0,255)
            overlay[regions['qa_missing_active']] = (0,180,255)
            Image.fromarray(overlay).save(out / 'qa_overlay.png')
            (out / 'review.html').write_text('<!doctype html><meta charset="utf-8"><title>Extraction review</title>'
                f'<h1>{html.escape(source.name)}</h1><p>{html.escape(summary["review_reasons"] or "No large omission flag; not a verified pass")}</p>'
                '<p>Panels: original / green mask outline / masked / removed. Native pixel dimensions.</p>'
                '<p>QA overlay: orange = suspected omitted low-motion pixels; magenta = dark subset; cyan = active omitted pixels. '
                'Candidate regions are heuristic and may contain background or overlays.</p><img src="qa_overlay.png">' + ''.join(reviews))
        save_json(out / 'summary.json', summary)
    except Exception as exc:
        summary.update(status='failure', failure_reason=f'{type(exc).__name__}: {exc}',
                       review_status='extraction_failure', review_reasons=f'{type(exc).__name__}: {exc}')
        save_json(out / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=ev9v_root() / 'Images')
    parser.add_argument('--output', type=Path, default=Path('artifacts/dynamic-pixel-oct1'))
    parser.add_argument('--limit', type=int)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--resume', action='store_true', help='Reuse completed clips from the same inventory/settings.')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    sources = sorted(p for p in args.source.iterdir() if p.is_dir())
    if args.limit:
        sources = sources[:args.limit]
    if args.resume:
        inventory = json.loads((args.output / 'inventory.json').read_text())
        settings = json.loads((args.output / 'settings.json').read_text())
        if inventory != [str(p) for p in sources] or settings['threshold'] != 12 or settings['max_frames'] != 64:
            raise ValueError('Resume requires the same complete source inventory and masking settings.')
    args.output.mkdir(parents=True, exist_ok=args.resume)
    save_json(args.output / 'inventory.json', [str(p) for p in sources])
    save_json(args.output / 'settings.json', dict(threshold=12, max_frames=64, opening=[3,3], closing=[5,5],
        iterations=1, source=str(args.source), clip_count=len(sources), qa_intensity_support_threshold=5,
        qa_dark_peak_threshold=12, qa_local_closing_kernel=[31,31], qa_flags=dict(low_motion=.10, dark=.05,
        total_missing=.15, contiguous_missing=.05, small_native_mask=.10),
        qa_note='QA only; does not alter the dynamic mask. Fractions use heuristic candidate area except small_native_mask.'))
    results = []
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        run_case = resume_or_process if args.resume else process
        for i, result in enumerate(pool.map(lambda p: run_case(p, args.output), sources), 1):
            results.append(result)
            if i % 25 == 0 or i == len(sources):
                print(f'{i}/{len(sources)} clips; {time.monotonic()-start:.1f}s; failures={sum(r["status"]=="failure" for r in results)}', flush=True)
    ranked = sorted(results, key=lambda r: (r['status']=='failure', r.get('review_status')=='suspected_bad_extraction',
                    r.get('missing_low_motion_fraction',0), r.get('suspected_missing_fraction',0)), reverse=True)
    fields = ['clip_id','source_path','status','failure_reason','review_status','review_reasons','frame_count',
              'final_mask_area_fraction','suspected_missing_fraction','missing_low_motion_fraction',
              'missing_dark_fraction','missing_static_visible_fraction','missing_active_fraction',
              'largest_missing_region_fraction','retained_low_motion_fraction','retained_dark_fraction']
    flagged = [r for r in ranked if r['review_status'] != 'no_large_omission_flag']
    for filename, rows in [('all_results.csv', ranked), ('flagged_clips.csv', flagged)]:
        with (args.output / filename).open('w') as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); writer.writeheader(); writer.writerows(rows)
    counts = {s: sum(r['review_status']==s for r in results) for s in ['extraction_failure','suspected_bad_extraction','no_large_omission_flag']}
    save_json(args.output / 'run_summary.json', dict(total_clips=len(results),total_frames=sum(r.get('frame_count',0) for r in results),
        counts=counts,elapsed_seconds_this_invocation=time.monotonic()-start, resumed=args.resume,
        complete=len(results)==len(sources)))
    rows = []
    for r in ranked:
        link = 'review.html' if r['status']=='success' else 'summary.json'
        rows.append(f'<tr><td><a href="clips/{html.escape(r["clip_id"])}/{link}">{html.escape(r["clip_id"])}</a></td>'
                    f'<td>{r["review_status"]}</td><td>{r.get("missing_low_motion_fraction",0):.1%}</td>'
                    f'<td>{r.get("missing_dark_fraction",0):.1%}</td><td>{html.escape(r["review_reasons"])}</td></tr>')
    (args.output / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>EV9V dynamic-pixel review</title>'
        '<style>body{font-family:sans-serif;margin:24px}td,th{padding:8px;border-bottom:1px solid #ccc}th{position:sticky;top:0;background:white}</style>'
        f'<h1>EV9V dynamic-pixel extraction</h1><p>{len(results)} clips. {html.escape(str(counts))}</p>'
        '<p>Ranked review candidates, not confirmed FOV errors. Completely black peripheral tissue is not identifiable '
        'from motion/intensity alone. Low-motion or dark areas retained inside the mask are preserved, not extraction failures.</p>'
        '<p><a href="flagged_clips.csv">Flagged clips CSV</a> | <a href="all_results.csv">All results CSV</a></p>'
        '<input id="q" placeholder="Filter ID, status, or reason" oninput="document.querySelectorAll(\'tbody tr\').forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(this.value.toLowerCase()))">'
        '<table><thead><tr><th>Clip</th><th>Status</th><th>Suspected missing low motion</th><th>Dark subset</th><th>Reasons</th></tr></thead><tbody>' + ''.join(rows) + '</tbody></table>')
    (args.output / 'README.txt').write_text('Dynamic pixel EV9V run\n\n'
        'Extraction: evenly sample up to 64 frames, max-minus-min >12 on verified JPEG 0-255 grayscale; '
        '3x3 ellipse opening, 5x5 ellipse closing, largest 8-connected component, enclosed-hole fill. '
        'Same mask applied to every original decoded frame, preserving color, dimensions, and retained pixel values. '
        'masked_frames.npz contains frames, frame_ids, frame_names; load with numpy.load. No cropping/resizing.\n\n'
        'QA candidate region: peak intensity >5, same small morphology, all components overlapping final mask, '
        'enclosed-hole fill; union with local 31x31 closing of final mask. Never used to change extraction. '
        'Suspected missing = candidate minus mask. Low motion <=12; dark = sampled motion <=12 and full-clip peak <=12; '
        'visible static = low motion and peak >12. Fractions divide by candidate area. '
        'Global flag cutoffs recorded in settings.json. Dark, motionless peripheral FOV may remain undetectable. '
        'Overlays/background can cause false positives. No reference FOV, confirmed accuracy, or causal claim about darkness. '
        'No large omission flag does not establish a correct extraction.\n\n'
        'Review index.html, flagged_clips.csv, per-clip review.html and qa_overlay.png. '
        'Retained low-motion/dark fractions describe preserved internal tissue, not missed areas.\n')
    print(json.dumps(counts), flush=True)


if __name__ == '__main__':
    main()
