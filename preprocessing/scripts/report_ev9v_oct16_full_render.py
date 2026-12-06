"""Render-stage preflight and reporting; never runs analysis or edits masks."""
import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
import numpy as np
import cv2

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from echo_fov.ev9v_oct16.config import load_config
from echo_fov.ev9v_oct16.manifest import load_rows,write_rows
from echo_fov.ev9v_oct16.audit import load_analysis,audit_row
from echo_fov.ev9v_oct16.models import atomic_json,digest
from echo_fov.ev9v_oct16.dynamic import sample_frames

def main():
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['prepare','render','audit','report','status'])
    args=p.parse_args(); cfg=load_config(ROOT/'configs/ev9v_oct16.yaml')
    out=Path(cfg['output_root']); folder=out/'logs/full_render'; folder.mkdir(parents=True,exist_ok=True)
    manifests=out/'manifests'; subset=manifests/'ev9v_oct16_render_eligible.csv'
    rows=load_rows(cfg); eligible=[r for r in rows if r['analysis_status']=='complete']
    failed=[r for r in rows if r['analysis_status']=='failed']
    if args.stage=='status':
        print(json.dumps(dict(total=len(rows),analysis=dict(Counter(r['analysis_status'] for r in rows)),
            eligible_render=dict(Counter(r['render_status'] for r in eligible)),
            eligible_audit=dict(Counter(r['audit_status'] for r in eligible)),
            free_disk_GiB=shutil.disk_usage(ROOT).free/1024**3),indent=2)); return
    if args.stage=='prepare':
        assert not (folder/'preflight.json').exists(), 'Preserve existing preflight'
        assert (len(rows),len(eligible),len(failed))==(5138,5131,7)
        rendered=[r for r in eligible if r['render_status']=='complete']
        assert len(rendered)==30
        assert sum(r['render_status']=='pending' for r in eligible)==5101
        assert shutil.disk_usage(ROOT).free>20*1024**3
        assert len({r['output_path'] for r in rows})==len(rows)
        saved={}; original={}
        for i,r in enumerate(eligible,1):
            meta,masks=load_analysis(r,cfg)
            saved[r['video_id']]=digest(out/'metadata'/(r['video_id']+'.json'))
            if r['render_status']=='complete':
                audit_row(r,cfg)
                original[r['video_id']]=dict(path=r['output_path'],sha256=digest(r['output_path']),
                    mtime_ns=Path(r['output_path']).stat().st_mtime_ns)
            del meta,masks
            if i%250==0: print(f'Validated saved analysis {i}/5131',flush=True)
        write_rows(subset,eligible)
        baseline=dict(total=5138,successful_analysis=5131,analysis_failures=7,already_rendered=30,
            pending_render=5101,free_disk_bytes=shutil.disk_usage(ROOT).free,
            config_sha256=cfg['config_sha256'],analysis_metadata_hashes=saved,original_videos=original,
            failed_rows=failed,subset_sha256=digest(subset))
        atomic_json(folder/'preflight.json',baseline)
        print('Preflight passed: 5138 total; 5131 eligible; 7 excluded; 30 verified resumable; 5101 pending.',flush=True)
        return
    baseline=json.loads((folder/'preflight.json').read_text())
    assert cfg['config_sha256']==baseline['config_sha256']
    assert digest(subset)==baseline['subset_sha256']
    if args.stage in {'render','audit'}:
        command=['.venv/bin/python','scripts/run_ev9v_oct16_pipeline.py',args.stage,
            '--config','configs/ev9v_oct16.yaml','--subset-manifest',str(subset)]
        if args.stage=='render': command.append('--resume')
        started=time.time()
        event=folder/(args.stage+'_'+str(time.time_ns())+'.json')
        atomic_json(event,dict(command=command,started_epoch=started,status='running'))
        with (folder/(args.stage+'_console.log')).open('a') as log:
            result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        record=dict(command=command,started_epoch=started,finished_epoch=time.time(),wall_seconds=time.time()-started,
            returncode=result.returncode,status='finished')
        atomic_json(event,record); atomic_json(folder/(args.stage+'_completed.json'),record)
        if args.stage=='render':
            write_rows(manifests/'ev9v_oct16_render_failures.csv',
                [r for r in load_rows(cfg) if r['analysis_status']=='complete' and r['render_status']=='failed'])
        print(json.dumps(record,indent=2)); return
    # Report only after every eligible row has explicit terminal statuses.
    assert all(r['render_status'] in {'complete','failed'} for r in eligible)
    assert all(r['audit_status'] in {'complete','failed'} for r in eligible)
    assert failed==baseline['failed_rows'], 'Excluded analysis failures were modified'
    for r in eligible:
        assert digest(out/'metadata'/(r['video_id']+'.json'))==baseline['analysis_metadata_hashes'][r['video_id']]
    for value in baseline['original_videos'].values():
        assert digest(value['path'])==value['sha256']
        assert Path(value['path']).stat().st_mtime_ns==value['mtime_ns'], 'Original render was recomputed'
    render_fail=[r for r in eligible if r['render_status']=='failed']
    # Audit can replace the row's generic warning; preserve exact render errors.
    render_fail=[dict(r,warning_message=json.loads((out/'metadata'/(r['video_id']+'.render.failure.json')).read_text())['warning_message']) for r in render_fail]
    audit_fail=[r for r in eligible if r['audit_status']=='failed']
    write_rows(manifests/'ev9v_oct16_render_failures.csv',render_fail)
    write_rows(manifests/'ev9v_oct16_render_audit_failures.csv',audit_fail)
    failure_review=[]
    for r in failed:
        record=dict(video_id=r['video_id'],input_path=r['input_path'],view_label=r['view_label'],
            frame_count=r['frame_count'],duration_seconds=r['duration_seconds'],failure_reason=r['warning_message'],
            dynamic_evidence_summary='',representative_original_frame='',
            recommended_action='Inspect source and segment layout manually; determine whether static/low-motion content is usable. Create a separately approved per-video manual mask/crop or exclude. Keep production thresholds unchanged.')
        try:
            indices,frames=sample_frames(r)
            gray=np.stack([cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in frames]); motion=np.ptp(gray,axis=0)
            path=folder/'analysis_failure_review'/(r['video_id']+'_original.png'); path.parent.mkdir(parents=True,exist_ok=True)
            assert cv2.imwrite(str(path),frames[len(frames)//2])
            record['representative_original_frame']=str(path)
            record['dynamic_evidence_summary']=json.dumps(dict(sample_count=len(indices),
                representative_frame_index=indices[len(indices)//2],raw_temporal_range_max=int(motion.max()),
                raw_temporal_range_mean=float(motion.mean()),raw_fraction_above_frozen_threshold=float((motion>12).mean()),
                interpretation='Full-clip raw range diagnostic only. Failure occurred in frozen segment-level support extraction; no new mask fitted.'))
        except Exception as exc: record['dynamic_evidence_summary']=f'Diagnostic decode failed: {type(exc).__name__}: {exc}'
        failure_review.append(record)
    write_rows(manifests/'ev9v_oct16_analysis_failures_review.csv',failure_review,list(failure_review[0]))
    complete=[r for r in eligible if r['render_status']=='complete']
    write_rows(manifests/'ev9v_oct16_model_ready.csv',
               [r for r in complete if r['audit_status']=='complete'])
    new=[r for r in complete if r['video_id'] not in baseline['original_videos']]
    video_bytes=sum(Path(r['output_path']).stat().st_size for r in complete)
    seen=set(); disk_bytes=0
    for base in [out,Path(cfg['review_root'])]:
        for path in base.rglob('*'):
            if path.is_file():
                stat=path.stat(); key=(stat.st_dev,stat.st_ino)
                if key not in seen: disk_bytes+=stat.st_size; seen.add(key)
    runs=[json.loads(p.read_text()) for p in folder.glob('render_*.json') if p.name!='render_completed.json']
    summary=dict(total_source_videos=len(rows),successfully_analyzed=len(eligible),analysis_failures=len(failed),
        rendered_successfully=len(complete),newly_rendered=len(new),resumed_preserved=30,
        render_failures=len(render_fail),audit_passed=sum(r['audit_status']=='complete' for r in eligible),
        audit_failed=len(audit_fail),unresolved_videos=sum(r['analysis_status']!='complete' or r['render_status']!='complete' or r['audit_status']!='complete' for r in rows),
        render_wall_seconds=sum(r.get('wall_seconds',0) for r in runs),
        median_render_seconds_new_videos=float(np.median([float(r['render_time_seconds']) for r in new])),
        final_video_bytes=video_bytes,total_output_bytes_deduplicated=disk_bytes,
        saved_analysis_metadata_unchanged=True,original_30_videos_unchanged=True,config_and_method_unchanged=True,
        full_analysis_rerun=False,excluded_analysis_failures_unchanged=True,
        audit_note='Audit CLI may return 1 because seven excluded analysis failures remain unresolved in the whole-dataset summary. Counts above concern eligible rendered videos.')
    atomic_json(folder/'summary.json',summary)
    atomic_json(manifests/'ev9v_oct16_render_summary.json',summary)
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
