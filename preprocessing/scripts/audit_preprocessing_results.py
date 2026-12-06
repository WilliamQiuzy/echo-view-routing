"""Read-only audit of saved masks and CSVs; writes a separate audit report.

Works in the handoff archive without source videos, model weights, or inference.
"""
import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def verify_case(row, run):
    case = run/'clips'/row['clip_id']
    summary = json.loads((case/'summary.json').read_text())
    arrays = []
    for name in ['final_mask.png', 'qa_candidate_region.png']:
        with Image.open(case/name) as image:
            array = np.array(image)
        assert array.ndim == 2 and array.dtype == np.uint8
        assert np.isin(array, [0, 255]).all(), (row['clip_id'], name)
        arrays.append(array > 0)
    mask, candidate = arrays
    assert mask.shape == candidate.shape == (summary['height'], summary['width'])
    assert not (mask & ~candidate).any()
    intersection, denominator = int((mask & candidate).sum()), int(candidate.sum())
    assert intersection == int(row['candidate_intersection_pixels'])
    assert denominator == int(row['candidate_region_pixels']) == summary['candidate_area_pixels']
    assert int(mask.sum()) == summary['final_mask_pixel_count']
    assert abs(100*intersection/denominator-float(row['candidate_region_coverage_estimate_percent'])) < 1e-9
    assert row['validated_fan_coverage_percent'] == ''
    for prefix in ['candidate', 'local']:
        for threshold in [80, 90]:
            flag = 100*int(row[f'{prefix}_intersection_pixels']) > threshold*int(row[f'{prefix}_region_pixels'])
            assert flag == (row[f'{prefix}_region_gt_{threshold}'] == 'True')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, default=ROOT/'artifacts/dynamic-pixel-oct1')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    run = args.run_root
    rows = read_csv(run/'fan-coverage/per_clip_coverage_90.csv')
    inventory = json.loads((run/'inventory.json').read_text())
    assert len(rows) == len(inventory) == len({row['clip_id'] for row in rows})
    assert {Path(p).name for p in inventory} == {r['clip_id'] for r in rows}
    with ThreadPoolExecutor(max_workers=8) as pool:
        summaries = list(pool.map(lambda row: verify_case(row, run), rows))
    thresholds = {}
    for prefix in ['candidate', 'local']:
        thresholds[prefix] = {}
        for threshold in [80, 90]:
            count = sum(r[f'{prefix}_region_gt_{threshold}']=='True' for r in rows)
            thresholds[prefix][str(threshold)] = dict(count_strictly_above=count,
                count_at_or_below=len(rows)-count, percent_of_clips_strictly_above=100*count/len(rows))
    report = dict(clips_verified=len(rows), total_frames=sum(r['frame_count'] for r in summaries),
        mask_pngs_recounted=len(rows)*2, threshold_flags_verified=len(rows)*4,
        image_shapes={f'{h}x{w}':n for (h,w),n in Counter((r['height'],r['width']) for r in summaries).items()},
        mask_pixel_range=[min(r['final_mask_pixel_count'] for r in summaries),max(r['final_mask_pixel_count'] for r in summaries)],
        candidate_pixel_range=[min(r['candidate_area_pixels'] for r in summaries),max(r['candidate_area_pixels'] for r in summaries)],
        processing_statuses=dict(Counter(r['status'] for r in summaries)),
        review_statuses=dict(Counter(r['review_status'] for r in summaries)), thresholds=thresholds,
        limitation='Checks saved artifact consistency, not true-fan correctness or source-frame equality. Local candidate areas use saved CSV counts.')
    output = args.output or run/'documentation-audit/recount.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
