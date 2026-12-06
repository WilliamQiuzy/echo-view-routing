"""Read-only method checks and dataset reporting for the authorized analysis run.

Does not perform inference, decode videos, render, or change segmentation settings.
"""
import argparse
import csv
import json
import math
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from echo_fov.ev9v_oct16.config import load_config
from echo_fov.ev9v_oct16.manifest import load_rows, write_rows
from echo_fov.ev9v_oct16.audit import load_analysis
from echo_fov.ev9v_oct16.models import atomic_json, digest
from echo_fov.ev9v_oct16.review import truth
from echo_fov.ev9v_oct16.sampling import sample_indices


def inventory(paths):
    return {str(p.relative_to(ROOT)): digest(p) for base in paths for p in sorted(base.rglob('*'))
            if p.is_file() and '__pycache__' not in str(p)}


def prepare(cfg, rows, folder):
    import torch
    assert len(rows) == 5138
    assert len({r['video_id'] for r in rows}) == 5138
    assert len({str(Path(cfg['output_root'])/'metadata'/(r['video_id']+'.json')) for r in rows}) == 5138
    assert len({r['output_path'] for r in rows}) == 5138
    assert torch.cuda.is_available(), 'CUDA unavailable'
    assert digest(cfg['checkpoint']) == cfg['checkpoint_sha256']
    assert shutil.disk_usage(ROOT).free > 20 * 1024**3
    complete = [r for r in rows if r['analysis_status'] == 'complete']
    for r in rows:
        assert json.loads(r['sampled_frame_indices']) == sample_indices(int(r['frame_count']))
    saved = {}
    for r in complete:
        meta, _ = load_analysis(r, cfg)
        saved[r['video_id']] = dict(metadata_sha256=digest(Path(cfg['output_root'])/'metadata'/(r['video_id']+'.json')),
            artifacts=meta['artifacts'])
    assert len(complete) == 30, f'Unexpected existing completion count: {len(complete)}'
    validation = ROOT/'ev9v_processed_oct16/logs/validation30'
    old = json.loads((validation/'baseline.json').read_text())
    assert set(old['video_ids']) == set(saved)
    assert all(digest(ROOT/p) == sha for p, sha in old['unchanged_method_sources'].items())
    protected = inventory([validation, ROOT/'ev9v_processed_oct16/logs/validation',
                           ROOT/'ev9v_processed_oct16/videos'])
    preflight = dict(manifest_count=len(rows),unique_ids=True,unique_analysis_paths=True,
        cuda_device=torch.cuda.get_device_name(0),checkpoint_sha256=digest(cfg['checkpoint']),
        disk_free_bytes=shutil.disk_usage(ROOT).free,sampling='N_sample = min(N_frames, 30)',
        resume_valid_count=len(saved),analysis_status_counts=dict(Counter(r['analysis_status'] for r in rows)),
        config_sha256=cfg['config_sha256'],source_sha256=cfg['source_sha256'],
        saved_analyses=saved,protected_validation_and_video_files=protected,
        frozen_manifest_sha256=digest(ROOT/'ev9v_processed_oct16/manifests/ev9v_oct16_manifest.frozen.json'))
    atomic_json(folder/'preflight.json',preflight)
    print(json.dumps({k:v for k,v in preflight.items() if k not in {'saved_analyses','protected_validation_and_video_files','source_sha256'}},indent=2))


def run(folder):
    """Run the exact authorized CLI, recording external GPU telemetry only."""
    command = ['.venv/bin/python','scripts/run_ev9v_oct16_pipeline.py','analyze',
               '--config','configs/ev9v_oct16.yaml','--resume']
    start=time.time()
    atomic_json(folder/'run_started.json',dict(command=command,started_epoch=start))
    peak=0
    with (folder/'analyze_console.log').open('w') as log, (folder/'gpu_samples.csv').open('w') as gpu:
        writer=csv.writer(gpu); writer.writerow(['epoch','gpu_memory_used_MiB','gpu_utilization_percent'])
        process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        while process.poll() is None:
            try:
                data=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu',
                                              '--format=csv,noheader,nounits'],text=True,timeout=10)
                for line in data.strip().splitlines():
                    memory,utilization=map(int,line.split(',')); peak=max(peak,memory)
                    writer.writerow([time.time(),memory,utilization])
                gpu.flush()
            except (OSError,ValueError,subprocess.SubprocessError): pass
            time.sleep(10)
        result=dict(command=command,started_epoch=start,finished_epoch=time.time(),
                    wall_seconds=time.time()-start,returncode=process.returncode,
                    sampled_peak_device_memory_MiB=peak,telemetry_interval_seconds=10)
        atomic_json(folder/'run_completed.json',result)
        print(json.dumps(result,indent=2))


def report(cfg, rows, folder):
    import cv2
    import numpy as np
    pre=json.loads((folder/'preflight.json').read_text())
    run_info=json.loads((folder/'run_completed.json').read_text())
    assert cfg['config_sha256']==pre['config_sha256'], 'Runtime method/config changed'
    assert len(rows)==5138
    assert not any(r['analysis_status'] not in {'complete','failed'} for r in rows), 'Analysis still incomplete'
    for name,sha in pre['protected_validation_and_video_files'].items():
        assert digest(ROOT/name)==sha, 'Protected validation output changed: '+name
    current_videos={str(p.relative_to(ROOT)) for p in (ROOT/'ev9v_processed_oct16/videos').rglob('*') if p.is_file()}
    old_videos={p for p in pre['protected_validation_and_video_files'] if p.startswith('ev9v_processed_oct16/videos/')}
    assert current_videos==old_videos, 'Processed video inventory changed'
    assert digest(ROOT/'ev9v_processed_oct16/manifests/ev9v_oct16_manifest.frozen.json')==pre['frozen_manifest_sha256']
    root=Path(cfg['output_root']); manifests=root/'manifests'
    records=[]; errors=[]; segment_families=Counter()
    historical={r['video_id']:r for r in csv.DictReader((root/'logs/validation30/per_video_reviewed.csv').open())}
    for r in rows:
        record=dict(r)
        record.update(geometry=r['selected_geometry'] or 'unknown', mask_area_ratio='',
                      detached_component_present=False,meaningful_detached_component=False,
                      detached_component_fraction='',qc_path='',qc_status='unavailable_analysis_failed',
                      prior_visual_category=historical.get(r['video_id'],{}).get('visual_category',''))
        if r['analysis_status']=='complete':
            try:
                meta,masks=load_analysis(r,cfg)
                if r['video_id'] in pre['saved_analyses']:
                    assert digest(root/'metadata'/(r['video_id']+'.json'))==pre['saved_analyses'][r['video_id']]['metadata_sha256']
                components=[s['final_components'] for s in meta['segments']]+[s['geometry_components'] for s in meta['segments']]
                record.update(mask_area_ratio=meta['components']['mask_area_ratio'],
                    detached_component_present=any(c['detached_component_present'] for c in components),
                    meaningful_detached_component=any(c['meaningful_detached_component'] for c in components),
                    detached_component_fraction=max(c['detached_component_fraction'] for c in components),
                    qc_path=str(root/'qc'/(r['video_id']+'_detailed.jpg')),qc_status='verified')
                # Decoding images only. Detailed QC already contains the required six views.
                assert cv2.imread(record['qc_path']) is not None, 'Missing detailed contact sheet'
                segment_families.update(s['geometry']['selected_geometry'] for s in meta['segments'])
                del masks,meta
            except Exception as exc:
                record['qc_status']='artifact_verification_failed'
                errors.append(dict(video_id=r['video_id'],error=f'{type(exc).__name__}: {exc}'))
        else:
            record['qc_path'],record['qc_status']=failure_qc(r,folder)
        records.append(record)
    write_rows(manifests/'ev9v_oct16_analysis_records.csv',records,list(records[0]))
    write_rows(manifests/'ev9v_oct16_analysis_artifact_issues.csv',errors,['video_id','error'])
    failures=[r for r in records if r['analysis_status']=='failed']
    write_rows(manifests/'ev9v_oct16_analysis_failures.csv',failures,list(records[0]))
    good=[r for r in records if r['analysis_status']=='complete']
    eligible=[r for r in good if truth(r['regular_fan']) and not truth(r['review_required'])
              and float(r['geometry_score'])>=cfg['geometry_confidence_threshold']
              and r['geometry_score_margin'] and float(r['geometry_score_margin'])>=cfg['geometry_margin_threshold']]
    random_regular=random.Random(325).sample(sorted(eligible,key=lambda r:r['video_id']),min(100,len(eligible)))
    subsets={
        'A_nonregular':[r for r in good if truth(r['nonregular_shape'])],
        'B_review_required':[r for r in records if truth(r['review_required'])],
        'C_fallback':[r for r in good if r['fallback_source']],
        'D_multiple_layouts':[r for r in good if int(r['number_of_segments'])>1],
        'E_detached_components':[r for r in good if r['detached_component_present']],
        'F_lowest_confidence':sorted(good,key=lambda r:(float(r['geometry_score']),r['video_id']))[:100],
        'G_random_regular_100':random_regular,
        'H_longest':sorted(good,key=lambda r:(-float(r['duration_seconds']),r['video_id']))[:100],
        'I_prior_visual_review':[r for r in records if r['prior_visual_category'].startswith(('REVIEW','FAIL'))],
    }
    categories={}
    for category,subset in subsets.items():
        write_rows(manifests/('ev9v_oct16_review_'+category+'.csv'),subset,list(records[0]))
        for r in subset: categories.setdefault(r['video_id'],[]).append(category)
    priority=[]
    for r in records:
        if r['video_id'] not in categories: continue
        priority.append(dict(video_id=r['video_id'],geometry=r['geometry'],geometry_score=r['geometry_score'],
            geometry_score_margin=r['geometry_score_margin'],review_reason=r['review_reason'],fallback_source=r['fallback_source'],
            crop_size=r['crop_size_original_pixels'],mask_area_ratio=r['mask_area_ratio'],qc_path=r['qc_path'],
            qc_status=r['qc_status'],subsets=';'.join(categories[r['video_id']]),analysis_status=r['analysis_status'],
            warning_message=r['warning_message'],prior_visual_category=r['prior_visual_category']))
    priority.sort(key=lambda r:(not bool(r['review_reason']),float(r['geometry_score'] or '-inf'),r['video_id']))
    write_rows(manifests/'ev9v_oct16_review_priority.csv',priority,list(priority[0]))
    distributions=[]
    for field in ['geometry_score','geometry_score_margin','mask_area_ratio','crop_size_original_pixels',
                  'number_of_segments','analysis_time_seconds','sample_count']:
        values=[float(r[field]) for r in good if r[field] not in ('',None) and math.isfinite(float(r[field]))]
        p5,q1,median,q3,p95=np.percentile(values,[5,25,50,75,95]) if values else [None]*5
        distributions.append(dict(metric=field,count=len(values),median=median,q1=q1,q3=q3,
                                  IQR=q3-q1 if values else None,p5=p5,p95=p95,mean=float(np.mean(values)) if values else None))
    write_rows(manifests/'ev9v_oct16_analysis_distributions.csv',distributions,list(distributions[0]))
    reasons=Counter(reason for r in records for reason in r['review_reason'].split(';') if reason)
    write_rows(manifests/'ev9v_oct16_analysis_review_reasons.csv',
               [dict(reason=k,count=v) for k,v in reasons.most_common()],['reason','count'])
    log=(folder/'analyze_console.log').read_text(errors='replace')
    warning_lines=Counter(line.strip() for line in log.splitlines() if 'WARNING' in line or 'FutureWarning' in line or 'DeprecationWarning' in line)
    atomic_json(folder/'runtime_warnings.json',dict(warning_lines))
    disk={}
    for name in ['masks','metadata','qc','logs','manifests','configs']:
        disk[name]=sum(p.stat().st_size for p in (root/name).rglob('*') if p.is_file())
    for name in ['metadata','qc']:
        disk['review_'+name]=sum(p.stat().st_size for p in (Path(cfg['review_root'])/name).rglob('*') if p.is_file())
    resumed=set(pre['saved_analyses'])
    new_good=[r for r in good if r['video_id'] not in resumed]
    failed_completed_segment_samples=0
    for r in failures:
        for evidence_path in (root/'masks'/r['video_id']).glob('segment_*/evidence.json'):
            failed_completed_segment_samples+=len(json.loads(evidence_path.read_text())['frames'])
    exact_inference_count=all('No dynamic support; cannot establish a reliable fan geometry' in r['warning_message'] for r in failures)
    known_frames_this_run=sum(int(r['sample_count']) for r in new_good)+failed_completed_segment_samples
    summary=dict(total_discovered=len(rows),analyzed_successfully=len(good),failed=len(failures),
        skipped_already_complete=len(resumed),newly_analyzed_successfully=len(new_good),
        regular_fan_count=sum(truth(r['regular_fan']) for r in good),
        nonregular_count=sum(truth(r['nonregular_shape']) for r in good),
        geometry_family_counts={family:sum(r['geometry']==family for r in good) for family in
                                ['sector','truncated_sector','trapezoid','rectangle','square','unknown']},
        segment_geometry_counts=dict(segment_families),
        unknown_count=sum(r['geometry']=='unknown' for r in records),
        unknown_or_uncertain_count=sum(r['geometry']=='unknown' or any(x in r['review_reason'].split(';') for x in ['LOW_GEOMETRY_CONFIDENCE','AMBIGUOUS_GEOMETRY']) for r in records),
        review_required_count=sum(truth(r['review_required']) for r in records),
        fallback_count=len(subsets['C_fallback']),multiple_layout_count=len(subsets['D_multiple_layouts']),
        detached_component_count=len(subsets['E_detached_components']),
        meaningful_detached_component_count=sum(r['meaningful_detached_component'] for r in good),
        total_sampled_frames_successful_dataset=sum(int(r['sample_count']) for r in good),
        total_sampled_frames_successful_this_run=sum(int(r['sample_count']) for r in new_good),
        total_sampled_frames_failed_completed_segments=failed_completed_segment_samples,
        total_fastsam_frames_this_run=known_frames_this_run if exact_inference_count else None,
        total_fastsam_frames_including_resumed=known_frames_this_run+sum(int(r['sample_count']) for r in good if r['video_id'] in resumed) if exact_inference_count else None,
        inference_count_note='Successful analyses plus completed segments before dynamic-evidence failures; failed dynamic segments exit before inference.' if exact_inference_count else 'Some failure stages may have partially inferred frames; successful counts are a lower bound.',
        wall_clock_analysis_seconds=run_info['wall_seconds'],
        median_analysis_seconds=float(np.median([float(r['analysis_time_seconds']) for r in good])),
        mean_analysis_seconds=float(np.mean([float(r['analysis_time_seconds']) for r in good])),
        sampled_peak_device_memory_MiB=run_info['sampled_peak_device_memory_MiB'],
        gpu_measurement='Device-wide nvidia-smi memory sampled every 10 seconds; not an exact per-process allocation peak',
        approximate_analysis_disk_bytes=sum(disk.values()),disk_bytes_by_directory=disk,
        subset_counts={k:len(v) for k,v in subsets.items()},review_priority_unique_count=len(priority),
        review_reason_counts=dict(reasons),artifact_verification_errors=len(errors),
        method_and_config_unchanged=True,prior_validation_preserved=True,full_rendering_started=False,
        existing_processed_video_count=len(current_videos),distributions=distributions,
        selection_policy=dict(random_seed=325,random_regular='100 sampled without replacement from all-segment regular, unflagged, score/margin above existing thresholds',
                              lowest_confidence='Lowest 100 representative geometry scores',longest='Longest 100 successfully analyzed clips',
                              deduplication='Unique IDs within each subset and combined priority; cross-subset memberships retained',
                              detached='Any detached final or fitted-geometry component in any segment, including tiny islands'),
        failure_reason_counts=dict(Counter(r['warning_message'] for r in failures)),
        limitations=['Automatic review flags do not replace human review. The 30-video validation identified four visually concerning but unflagged cases; historical labels remain preserved.',
                     'Failed-analysis contact sheets explicitly mark unavailable segmentation and crop panels; they are diagnostic only, not valid masks.',
                     'Analysis-only run: downstream rendering and full-video technical audit remain pending.'])
    atomic_json(manifests/'ev9v_oct16_analysis_summary.json',summary)
    atomic_json(folder/'analysis_summary.json',summary)
    print(json.dumps(summary,indent=2))


def failure_qc(row,folder):
    """Diagnostic source samples only; no inference, fitting, or analysis retry."""
    import cv2
    import numpy as np
    from echo_fov.ev9v_oct16.dynamic import sample_frames
    from echo_fov.ev9v_oct16.review import fit_panel_image,save_image
    import textwrap
    frames=[]
    error=''
    try:
        indices,frames=sample_frames(row)
        gray=np.stack([cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY) for frame in frames])
        # Display the unthresholded frozen temporal-range evidence, not a new mask.
        motion=np.ptp(gray,axis=0).astype('uint8')
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}'
        motion=np.zeros((240,320),np.uint8)
    black=np.zeros((240,320,3),np.uint8)
    panels=[(frames[len(frames)//2] if frames else black,'Representative original' if frames else 'Original unavailable'),
            (motion,'Raw sampled temporal range (0-255)'),
            (black,'Selected FastSAM: unavailable'),(black,'Fitted geometry: unavailable'),
            (black,'Final mask: unavailable'),(black,'Crop boundary: unavailable')]
    sheet=np.zeros((690,960,3),np.uint8)
    for i,(image,title) in enumerate(panels):
        y,x=(i//3)*290,(i%3)*320
        sheet[y:y+240,x:x+320]=fit_panel_image(image)
        cv2.putText(sheet,title,(x+3,y+257),cv2.FONT_HERSHEY_SIMPLEX,.39,(255,255,255),1)
    message='ANALYSIS FAILURE '+row['video_id']+': '+row['warning_message']
    if error: message+='; QC decode: '+error
    for i,line in enumerate(textwrap.wrap(message,130)[:5]):
        cv2.putText(sheet,line,(5,600+i*17),cv2.FONT_HERSHEY_SIMPLEX,.38,(0,200,255),1)
    path=folder/'failure_qc'/(row['video_id']+'.jpg'); save_image(path,sheet)
    return str(path),'failure_diagnostic_source_unavailable' if error else 'failure_diagnostic_only'


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=['prepare','run','report','status'])
    args=parser.parse_args()
    cfg=load_config(ROOT/'configs/ev9v_oct16.yaml')
    folder=ROOT/'ev9v_processed_oct16/logs/full_analysis'; folder.mkdir(parents=True,exist_ok=True)
    if args.stage=='run': run(folder); return
    rows=load_rows(cfg)
    if args.stage=='status':
        start=json.loads((folder/'run_started.json').read_text())['started_epoch']
        complete=[r for r in rows if r['analysis_status']=='complete']
        elapsed=time.time()-start
        newly=len(complete)-30
        print(json.dumps(dict(statuses=dict(Counter(r['analysis_status'] for r in rows)),
            elapsed_seconds=round(elapsed),estimated_remaining_seconds=round(elapsed/max(1,newly)*(len(rows)-len(complete))),
            review_required=sum(truth(r['review_required']) for r in complete),
            free_disk_GiB=round(shutil.disk_usage(ROOT).free/1024**3,2)),indent=2))
        return
    if args.stage=='prepare': prepare(cfg,rows,folder)
    else: report(cfg,rows,folder)


if __name__=='__main__': main()
