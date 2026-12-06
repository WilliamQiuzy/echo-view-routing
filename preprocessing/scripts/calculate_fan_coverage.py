"""Evaluate saved masks against explicit references and transparent QA proxies.

No automated candidate is treated as ground truth. Missing approved annotations
produce null validated scores, not synthetic fan labels.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import csv
import html
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import cv2
import numpy as np
from PIL import Image
from echo_fov.coverage import calculate_coverage

PROJECT = Path(__file__).resolve().parents[1]


def load_mask(path):
    with Image.open(path) as im:
        values = np.array(im)
    if values.ndim != 2 or not ((values == 0) | (values == 255)).all():
        raise ValueError(f'Expected a 2D binary 0/255 PNG: {path}')
    return values > 0


def calculate_clip(source, run_root, draft):
    clip_id = Path(source).name
    case = run_root / 'clips' / clip_id
    row = dict(clip_id=clip_id, source_path=source, estimate_status='ok',
        candidate_region_coverage_estimate_percent=None, candidate_region_gt_80=None,
        candidate_region_pixels=None, candidate_intersection_pixels=None,
        local_region_coverage_estimate_percent=None, local_region_gt_80=None,
        local_region_pixels=None, local_intersection_pixels=None,
        threshold_disagreement=None, validated_fan_coverage_percent=None,
        validated_reference_status='unavailable', draft_fan_coverage_percent=None,
        draft_mask_precision_percent=None, draft_reference_path=None,
        review_path=f'../clips/{clip_id}/review.html', failure_reason=None)
    try:
        mask = load_mask(case / 'final_mask.png')
        # Existing broad QA includes filled intensity support attached to the
        # extracted mask plus local closing. It may include interface artifacts.
        candidate = load_mask(case / 'qa_candidate_region.png')
        broad = calculate_coverage(mask, candidate)
        closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)),
            borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        local = calculate_coverage(mask, mask | closed)
        row.update(candidate_region_coverage_estimate_percent=broad['coverage_percent'],
            candidate_region_gt_80=broad['coverage_gt_80'],
            candidate_region_pixels=broad['reference_pixels'],
            candidate_intersection_pixels=broad['intersection_pixels'],
            local_region_coverage_estimate_percent=local['coverage_percent'],
            local_region_gt_80=local['coverage_gt_80'],
            local_region_pixels=local['reference_pixels'],
            local_intersection_pixels=local['intersection_pixels'],
            threshold_disagreement=broad['coverage_gt_80'] != local['coverage_gt_80'])
        if draft and clip_id == draft['clip_id']:
            metrics = calculate_coverage(mask, load_mask(draft['mask_path']))
            row.update(draft_fan_coverage_percent=metrics['coverage_percent'],
                draft_mask_precision_percent=metrics['precision_percent'],
                draft_reference_path=str(draft['mask_path']))
    except Exception as exc:
        row.update(estimate_status='failure', failure_reason=f'{type(exc).__name__}: {exc}')
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, default=PROJECT/'artifacts/dynamic-pixel-oct1')
    args = parser.parse_args()
    root = args.run_root
    out = root / 'fan-coverage'
    out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    inventory = json.loads((root / 'inventory.json').read_text())
    draft_dir = PROJECT/'artifacts/annotations/ev9v/ev9v_demo_001_v2'
    draft = None
    if (draft_dir / 'polygon.json').exists():
        draft = json.loads((draft_dir/'polygon.json').read_text())
        draft['mask_path'] = draft_dir/'fov_mask.png'
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(lambda source: calculate_clip(source, root, draft), inventory))
    assert len(rows) == len(inventory) == len({r['clip_id'] for r in rows})
    rows.sort(key=lambda r: r['candidate_region_coverage_estimate_percent'] if r['estimate_status']=='ok' else -1)
    for filename, selected in [('per_clip_coverage.csv', rows),
                              ('candidate_coverage_at_or_below_80.csv', [r for r in rows if r['candidate_region_gt_80'] is False]),
                              ('proxy_threshold_disagreement.csv', [r for r in rows if r['threshold_disagreement']])]:
        with (out / filename).open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(selected)
    valid = [r for r in rows if r['estimate_status']=='ok']
    broad_pass = sum(r['candidate_region_gt_80'] is True for r in rows)
    local_pass = sum(r['local_region_gt_80'] is True for r in rows)
    summary = dict(total_ev9v_clips=len(rows), clips_with_estimates=len(valid), failed_estimates=len(rows)-len(valid),
        threshold_percent=80, comparison='strictly greater than',
        candidate_region_proxy=dict(count_gt_80=broad_pass, percent_of_all_clips_gt_80=100*broad_pass/len(rows),
            count_at_or_below_80=sum(r['candidate_region_gt_80'] is False for r in rows)),
        local_region_proxy=dict(count_gt_80=local_pass, percent_of_all_clips_gt_80=100*local_pass/len(rows)),
        threshold_disagreements=sum(bool(r['threshold_disagreement']) for r in rows),
        approved_reference_count=0, validated_fan_coverage_population_percent_gt_80=None,
        draft_reference_results=[{k:r[k] for k in ['clip_id','draft_fan_coverage_percent','draft_mask_precision_percent','draft_reference_path']} for r in rows if r['draft_reference_path']],
        limitations=['These are coverage estimates against QA regions, not validated full-fan coverage.',
            'Both proxies depend on the evaluated dynamic mask and are not independent references.',
            'The broad candidate can include background and interface labels, reducing estimated coverage.',
            'Local closing cannot recover large or entirely invisible peripheral areas, inflating estimated coverage.',
            'These two estimates are sensitivity comparisons, not lower/upper bounds on true fan coverage.',
            'One nonrectangular draft annotation was available; the earlier rectangular demo was excluded.',
            'Unannotated true fan coverage and the true population percentage above 80% remain unknown.'])
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    (out/'method.txt').write_text('Coverage = 100 * intersection(extracted_mask, supplied_region) / area(supplied_region).\n'
        'Strict >80 uses integer comparison: 5*intersection > 4*region_pixels. Exactly 80 does not pass.\n'
        'The population denominator is all inventoried EV9V clips; failed estimates, if any, are reported separately.\n'
        'Candidate region is the existing qa_candidate_region.png; see ../settings.json and ../README.txt for its construction.\n'
        'Local region is final_mask OR a 31x31 elliptical morphological closing of final_mask with zero-valued exterior.\n'
        'Neither region is an independent full-fan reference. Do not label these proxy scores as measured true fan coverage.\n'
        'Proxy precision would be 100% by construction because both regions contain final_mask, so it is not reported.\n'
        'validated_fan_coverage_percent is blank for all clips; approved references are unavailable.\n'
        'Draft annotation comparison is separate and is not extrapolated to other clips.\n'
        'No source frames, extraction masks, or annotations were changed.\n'
        'Reproduce with: .venv/bin/python scripts/calculate_fan_coverage.py\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bins = np.arange(0, 102, 2)
    ax.hist([r['candidate_region_coverage_estimate_percent'] for r in valid], bins=bins,
            label='Broad candidate proxy', alpha=.65, color='#176eaa')
    ax.hist([r['local_region_coverage_estimate_percent'] for r in valid], bins=bins,
            label='Local closing proxy', histtype='step', linewidth=2, color='#cc6600')
    ax.axvline(80, color='#aa2222', linestyle='--', label='80% threshold')
    ax.set(xlim=(0,100), xlabel='Coverage of proxy region (%) — not validated full-fan coverage',
        ylabel='Number of EV9V clips', title='Dynamic-pixel coverage estimates: all 5,138 EV9V clips')
    ax.legend(); fig.tight_layout(); fig.savefig(out/'coverage_distribution.png', dpi=150); plt.close(fig)
    chunks=['<!doctype html><meta charset="utf-8"><title>Coverage estimates for EV9V</title>',
        '<style>body{font:16px system-ui;margin:28px;line-height:1.5}td,th{padding:8px;border-bottom:1px solid #ccc;text-align:left}th{position:sticky;top:0;background:white}.note{padding:16px;background:#fff1cf}img{max-width:100%}</style>',
        '<h1>EV9V coverage estimates</h1>',
        f'<p><strong>Broad candidate proxy: {broad_pass:,}/{len(rows):,} clips ({100*broad_pass/len(rows):.2f}%) have estimated coverage strictly greater than 80%.</strong></p>',
        f'<p>Local closing proxy: {local_pass:,}/{len(rows):,} ({100*local_pass/len(rows):.2f}%). {summary["threshold_disagreements"]} clips change classification between proxies.</p>',
        '<p class="note">These are automatic QA-region estimates, not measured full-fan coverage. Only one draft fan outline is available. True full-dataset coverage above 80% is unknown. Both proxies depend on the dynamic mask; their agreement does not validate correctness.</p>',
        '<p><a href="per_clip_coverage.csv">Every clip (CSV)</a> · <a href="candidate_coverage_at_or_below_80.csv">Candidate estimates at or below 80%</a> · <a href="proxy_threshold_disagreement.csv">Proxy disagreements</a> · <a href="summary.json">Summary</a> · <a href="method.txt">Method and limitations</a></p>',
        '<img src="coverage_distribution.png" alt="Histogram comparing two coverage estimates">',
        '<p>Sorted by broad proxy coverage, lowest first. The review link shows extraction and QA regions. Blank validated coverage fields in the CSV mean no approved reference is available.</p>',
        '<input placeholder="Filter clip ID" oninput="document.querySelectorAll(\'tbody tr\').forEach(r=>r.hidden=!r.textContent.includes(this.value))">',
        '<table><thead><tr><th>Clip</th><th>Broad proxy coverage</th><th>&gt;80%?</th><th>Local proxy coverage</th><th>Disagreement?</th></tr></thead><tbody>']
    for r in rows:
        if r['estimate_status']=='ok':
            chunks.append(f'<tr><td><a href="{html.escape(r["review_path"])}">{html.escape(r["clip_id"])}</a></td>'
                f'<td>{r["candidate_region_coverage_estimate_percent"]:.2f}%</td><td>{r["candidate_region_gt_80"]}</td>'
                f'<td>{r["local_region_coverage_estimate_percent"]:.2f}%</td><td>{r["threshold_disagreement"]}</td></tr>')
    chunks.append('</tbody></table>')
    (out/'index.html').write_text(''.join(chunks))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
