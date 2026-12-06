"""Verify restored methods, then inventory and freeze a separate full experiment."""
import argparse
from collections import Counter
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

from ev9v_full_common import (sha256, atomic_json, read_csv, write_csv, prepare_segment,
    rank_candidates, finalize_segment, method_segments, geo, VERSIONS)
from run_fastsam_fan import inventory
from echo_fov.paths import ev9v_root

ROOT = Path('artifacts/ev9v_full_v2_v3_comparison')
PILOTS = [Path('artifacts/ev9v_fastsam_pilot_20'+suffix) for suffix in ['', '_v2', '_v3']]
CODE = [Path(p) for p in ['scripts/run_fastsam_fan.py','scripts/ev9v_full_common.py',
    'scripts/run_fastsam_full.py','src/echo_fov/fastsam_geometry.py','src/echo_fov/fan_boundaries.py',
    'src/echo_fov/dynamic_pixels.py']]


def settings(method):
    old = yaml.safe_load((PILOTS[1 if method=='v2' else 2]/'pilot_run_config.yaml').read_text())
    keys = ['image_size','confidence','candidate_threshold','min_area','max_area','consensus_threshold',
        'layout_iou','boundary_band_px','max_far_outside_fraction','temporal_path_weight','sample_frames','seed',
        'dynamic_noise_floor','evidence_floor','boundary_max_gap','side_smoothing_window','distal_smoothing_window',
        'boundary_max_smoothing_shift','fastsam_min_boundary_agreement','fastsam_boundary_weight']
    result = {key:old[key] for key in keys if key in old}
    # Identical evaluation settings, isolated from V2's segmentation logic.
    result.update(dynamic_noise_floor=1., evidence_floor=.04, method=method,
        algorithm_version=VERSIONS[method], model=str(Path('FastSAM-s.pt').resolve()),
        half=False, use_fastsam=True, layout_window_radius=2,
        write_masked_video=True, detailed_random_count=20, output_level='compact', device='auto')
    return result


def tree_hashes(root):
    return {p.relative_to(root).as_posix():sha256(p) for p in sorted(root.rglob('*')) if p.is_file()}


def verify_methods(root):
    root.mkdir(parents=True, exist_ok=True)
    (root/'logs').mkdir(exist_ok=True)
    historical = json.loads((PILOTS[1]/'v2_provenance.json').read_text())
    assert historical['src/echo_fov/fastsam_geometry.py'] == sha256('src/echo_fov/fastsam_geometry.py')
    assert historical['FastSAM-s.pt'] == sha256('FastSAM-s.pt')
    results = []
    for method, pilot in [('v2',PILOTS[1]),('v3',PILOTS[2])]:
        cfg = settings(method)
        for row in read_csv(pilot/'ev9v_pilot_20_manifest.csv'):
            folder = Path(row['output_path'])
            fm = read_csv(folder/'frame_metrics.csv')
            indices = [int(m['frame_number']) for m in fm]
            frames = [cv2.imread(str(folder/'sampled_frames'/f'{idx:06d}.png')) for idx in indices]
            expected_segments = read_csv(folder/'segment_summary.csv')
            layouts = method_segments(method, frames, cfg)
            assert len(layouts)==len(expected_segments), (method,row['pilot_index'],'segment count')
            matching = selected_matching = total = 0
            for sid, (start,end) in enumerate(layouts):
                field = prepare_segment(method, frames[start:end], cfg)
                old = folder/'segments'/f'segment_{sid:03d}'
                expected_base = cv2.imread(str(old/('fitted_geometry_mask.png' if method=='v2' else 'image_boundary_mask.png')),0)>0
                assert np.array_equal(field['mask'],expected_base), (method,row['pilot_index'],'base mask')
                sets, previous = [], None
                for pos in range(start,end):
                    idx = indices[pos]
                    d = folder/'candidate_diagnostics'/f'{idx:06d}'
                    scores = read_csv(d/'scores.csv')
                    ordered = sorted(scores,key=lambda s:int(s['candidate_id']))
                    candidates = [cv2.imread(str(d/f'candidate_{int(s["candidate_id"]):03d}.png'),0)>0 for s in ordered]
                    eligible = {int(s['candidate_id']) for s in ordered if s['native_prompt_eligible']=='True'}
                    ranked,_ = rank_candidates(method,candidates,eligible,field,frames[pos],previous,cfg)
                    usable = [r for r in ranked if r[0]['accepted']][:5]
                    sets.append(usable)
                    if usable:
                        previous=usable[0][1]
                path = geo.temporal_path(sets,field['mask'],cfg['temporal_path_weight'])
                chosen = [item[1] if item else np.zeros_like(field['mask']) for item in path]
                selected_matching += sum((item[0]['candidate_id'] if item else -1)==int(fm[start+i]['selected_candidate_id']) for i,item in enumerate(path))
                output = finalize_segment(method,field,chosen,cfg)
                final = cv2.imread(str(old/'cleaned_consensus_mask.png'),0)>0
                total += final.size
                matching += int((output['final']==final).sum())
                assert np.array_equal(output['final'],final), (method,row['pilot_index'],'final mask')
            assert selected_matching==len(fm),(method,row['pilot_index'],'candidate path')
            results.append(dict(method=method,pilot_index=row['pilot_index'],video_id=row['video_id'],
                segments=len(layouts),base_masks_identical=True,final_masks_identical=True,
                matching_pixels=matching,total_pixels=total,matching_selected_candidates=selected_matching,
                sampled_frames=len(fm),source='saved pilot frames and raw FastSAM candidates; no model inference'))
            print(method,row['pilot_index'],'exact masks and candidate path reproduced',flush=True)
    write_csv(root/'logs/method_reproducibility.csv',results)
    atomic_json(root/'logs/method_reproducibility.json',dict(passed=True,
        v2_geometry_source_hash_matches_pilot=True,v2_v3_independent_branches=True,
        pilot_videos_replayed_per_method=20,all_final_masks_pixel_identical=True,
        limitation='Old v2 runner has no git checkpoint. Its orchestration is reconstructed around the byte-identical original geometry module. Five-sample local geometry layout detection agrees on all pilot cases; historical behavior for unseen layout changes is not established.',
        code_sha256={str(p):sha256(p) for p in CODE if p.exists()}))


def environment():
    import torch
    import ultralytics
    commit = subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True)
    return dict(git_commit=commit.stdout.strip() if commit.returncode==0 else 'unavailable: repository has no commits',
        python=sys.version,platform=platform.platform(),pytorch=torch.__version__,ultralytics=ultralytics.__version__,
        cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
        model_filename='FastSAM-s.pt',model_sha256=sha256('FastSAM-s.pt'),random_seed=325)


def prepare(args):
    root=args.output.resolve()
    proof=json.loads((root/'logs/method_reproducibility.json').read_text())
    assert proof['passed'] and proof['all_final_masks_pixel_identical']
    assert (root/'logs/test_result.txt').exists(),'Run and record required tests before preparing the manifest'
    manifest=root/'manifests/ev9v_full_manifest.csv'
    if manifest.exists():
        raise ValueError('Shared manifest already exists; resume the frozen experiment rather than rediscovering')
    for name in ['manifests','v2','v3','comparison','logs','configs']:
        (root/name).mkdir(parents=True,exist_ok=True)
    rows=[]
    for r in inventory(args.input.resolve(),root):
        row=dict(video_id=r['video_id'],relative_path=r['relative_input_path'],absolute_input_path=r['input_path'],
                 view_label=r['view_label'],file_size=r['file_size'],metadata_error=r['failure_message'])
        row.update({k:r.get(k,'') for k in ['frame_count','fps','width','height','duration']})
        rows.append(row)
    write_csv(manifest,rows)
    totals=dict(videos=len(rows),total_frames=sum(int(r['frame_count'] or 0) for r in rows),
        total_duration_seconds=sum(float(r['duration'] or 0) for r in rows),
        input_bytes=sum(int(r['file_size']) for r in rows),view_distribution=dict(sorted(Counter(r['view_label'] or 'UNKNOWN' for r in rows).items())),
        metadata_errors=sum(bool(r['metadata_error']) for r in rows),expected_count=5138,count_matches_expected=len(rows)==5138)
    atomic_json(root/'manifests/inventory_summary.json',totals)
    if len(rows)!=5138:
        raise ValueError(f'Discovered {len(rows)}, expected 5138; inspect inventory before inference')
    # Conservative pilot-derived video size, generous compact metadata/QC budget,
    # and an allowance for selectively retained candidates and comparisons.
    frames_per_method=totals['total_frames']
    storage={}
    for method,pilot in [('v2',PILOTS[1]),('v3',PILOTS[2])]:
        old=read_csv(pilot/'ev9v_pilot_20_manifest.csv')
        rates=[(Path(r['output_path'])/'masked_video.mp4').stat().st_size/int(r['frame_count']) for r in old]
        video_bytes=int(frames_per_method*max(rates)*2)
        compact_bytes=len(rows)*2*1024**2
        diagnostic_allowance=3*1024**3
        storage[method]=dict(masked_video_estimate_bytes=video_bytes,
            compact_outputs_estimate_bytes=compact_bytes,selective_diagnostics_allowance_bytes=diagnostic_allowance,
            total_estimate_bytes=video_bytes+compact_bytes+diagnostic_allowance)
    available=shutil.disk_usage(root).free
    comparison_bytes=3*1024**3
    required=sum(s['total_estimate_bytes'] for s in storage.values())+comparison_bytes
    storage.update(available_bytes=available,comparison_estimate_bytes=comparison_bytes,
        total_estimate_bytes=required,reserve_bytes=20*1024**3,sufficient=available>required+20*1024**3,
        basis='2x maximum pilot masked-video bytes/frame, 2 MiB compact outputs/video/method, 3 GiB selective diagnostics/method, 3 GiB comparison')
    atomic_json(root/'logs/storage_estimate.json',storage)
    print(json.dumps(dict(inventory=totals,storage=storage),indent=2),flush=True)
    if not storage['sufficient']:
        raise ValueError('Insufficient space for the frozen output plan; inference not started')
    source_hashes={str(p):sha256(p) for p in CODE}
    code_sha=__import__('hashlib').sha256(json.dumps(source_hashes,sort_keys=True).encode()).hexdigest()
    atomic_json(root/'configs/source_hashes.json',source_hashes)
    for p in CODE:
        dst=root/'configs/source_snapshot'/p
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,dst)
    env=environment()
    for method in ['v2','v3']:
        cfg=settings(method)
        cfg.update(manifest_sha256=sha256(manifest),code_sha256=code_sha,
                   shared_manifest=str(manifest),model_sha256=env['model_sha256'])
        (root/'configs'/f'{method}_config_frozen.yaml').write_text(yaml.safe_dump(cfg,sort_keys=True))
        atomic_json(root/method/'environment.json',env)
        command=f'.venv/bin/python scripts/run_fastsam_full.py --experiment {args.output} --method {method} --resume'
        (root/method/'run_environment.txt').write_text(json.dumps(env,indent=2)+'\nExecution command:\n'+command+'\n')
    atomic_json(root/'configs/preserved_pilot_checksums.json',{str(p.resolve()):tree_hashes(p) for p in PILOTS})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT)
    p.add_argument('--input',type=Path,default=ev9v_root())
    p.add_argument('--verify-methods',action='store_true')
    args=p.parse_args()
    if args.verify_methods:
        verify_methods(args.output)
    else:
        prepare(args)


if __name__=='__main__':
    main()
