"""Sequential, resumable full-manifest EV9V execution with explicit v2/v3 methods."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import gc
import json
import logging
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from ev9v_full_common import (sha256, atomic_json, load_manifest, read_csv, write_csv, video_dir,
    process_video, verify_outputs, mark_complete, TERMINAL, VERSIONS)


def utc():
    return datetime.now(timezone.utc).isoformat()


def load_run(experiment, method):
    config_path = experiment/'configs'/f'{method}_config_frozen.yaml'
    cfg = yaml.safe_load(config_path.read_text())
    assert cfg['method']==method and cfg['algorithm_version']==VERSIONS[method]
    cfg['config_sha256']=sha256(config_path)
    manifest=Path(cfg['shared_manifest'])
    assert sha256(manifest)==cfg['manifest_sha256'],'Shared manifest changed'
    source_hashes=json.loads((experiment/'configs/source_hashes.json').read_text())
    for name,digest in source_hashes.items():
        assert sha256(name)==digest, f'Frozen execution code changed: {name}'
    assert Path(cfg['model']).name=='FastSAM-s.pt' and sha256(cfg['model'])==cfg['model_sha256']
    return cfg,load_manifest(manifest)


def load_status(root, method, manifest):
    path=root/f'{method}_video_status.csv'
    if path.exists():
        rows=read_csv(path)
        expected=[(r['video_id'],r['relative_path'],r['absolute_input_path']) for r in manifest]
        assert [(r['video_id'],r['relative_path'],r['absolute_input_path']) for r in rows]==expected,'Status differs from shared manifest'
        return rows
    return [dict(r,processing_status='pending',failure_message='',processing_seconds=0.,attempt_count=0,
                 completed_at='',output_path=str(video_dir(root,r)),verified=False) for r in manifest]


def checkpoint(root, method, rows, segments):
    write_csv(root/f'{method}_video_status.csv',rows)
    write_csv(root/f'{method}_failures.csv',[r for r in rows if r['processing_status']=='failed_with_reason'])
    write_csv(root/f'{method}_segment_metrics.csv',[s for group in segments.values() for s in group])
    counts=Counter(r['processing_status'] for r in rows)
    times=[float(r.get('processing_seconds',0) or 0) for r in rows if r['processing_status'] in TERMINAL]
    summary=dict(method=method,manifest_videos=len(rows),completed=counts['completed'],
        failed=counts['failed_with_reason'],pending=len(rows)-counts['completed']-counts['failed_with_reason'],
        total_processing_seconds=sum(times),average_processing_seconds=float(np.mean(times)) if times else 0,
        median_processing_seconds=float(np.median(times)) if times else 0,
        total_segments=sum(len(s) for s in segments.values()),
        fallback_videos=sum(str(r.get('fallback_status','')).lower()=='true' for r in rows if r['processing_status']=='completed'),
        last_updated=utc())
    write_csv(root/f'{method}_summary.csv',[summary])
    return summary


def run(args):
    experiment=args.experiment.resolve()
    root=experiment/args.method
    cfg,manifest=load_run(experiment,args.method)
    if args.method=='v3':
        previous=json.loads((experiment/'v2/run_complete.json').read_text())
        assert previous['manifest_sha256']==cfg['manifest_sha256'] and previous['pending']==0,'V2 must finish first'
    root.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(filename=experiment/'logs'/f'{args.method}_full_run.log',level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s',force=True)
    rows=load_status(root,args.method,manifest)
    if args.retry_failed and any(r['processing_status']=='pending' for r in rows):
        raise ValueError('--retry-failed requires an already accounted-for run')
    segment_path=root/f'{args.method}_segment_metrics.csv'
    segments={}
    if segment_path.exists():
        for s in read_csv(segment_path):
            if 'segment_id' in s:
                segments.setdefault(s['video_id'],[]).append(s)
    checkpoint(root,args.method,rows,segments)
    start=time.monotonic()
    import torch
    from ultralytics import FastSAM
    torch.set_num_threads(4)
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    random.seed(cfg['seed'])
    device=('0' if torch.cuda.is_available() else 'cpu') if cfg['device']=='auto' else cfg['device']
    # Global model/setup failures stop before falsely blaming every input video.
    model=FastSAM(cfg['model'])
    detailed=set(random.Random(cfg['seed']).sample([r['video_id'] for r in rows],min(len(rows),cfg['detailed_random_count'])))
    write_csv(root/'detailed_random_qc.csv',[dict(video_id=r['video_id'],relative_path=r['relative_path']) for r in rows if r['video_id'] in detailed])
    skipped=0
    for number,row in enumerate(rows,1):
        out=video_dir(root,row)
        if args.retry_failed and row['processing_status']!='failed_with_reason':
            continue
        if row['processing_status']=='completed':
            okay,reason=verify_outputs(row,out,cfg)
            if okay:
                if not args.resume:
                    raise ValueError('Existing completed outputs: use --resume')
                skipped+=1
                row['verified']=True
                continue
            logging.warning('%s failed resume integrity: %s; reprocessing this video',row['video_id'],reason)
        elif row['processing_status']=='failed_with_reason' and args.resume and not args.retry_failed:
            skipped+=1
            continue
        if shutil.disk_usage(root).free<5*1024**3:
            checkpoint(root,args.method,rows,segments)
            raise RuntimeError('Free disk below 5 GiB; safely stopped with pending records for resume')
        begin=time.monotonic()
        row.update(processing_status='processing',attempt_count=int(row.get('attempt_count',0))+1,verified=False)
        checkpoint(root,args.method,rows,segments)
        try:
            if Path(row['absolute_input_path']).stat().st_size!=int(row['file_size']):
                raise ValueError('Input file size differs from shared manifest')
            quality=process_video(row,out,args.method,cfg,model,device,detailed=row['video_id'] in detailed)
            mark_complete(row,out,cfg)
            row.update(quality,processing_status='completed',failure_message='',verified=True,completed_at=utc())
            segments[row['video_id']]=read_csv(out/'segment_summary.csv')
        except Exception as exc:
            row.update(processing_status='failed_with_reason',failure_message=f'{type(exc).__name__}: {exc}',completed_at=utc())
            segments.pop(row['video_id'],None)
            out.mkdir(parents=True,exist_ok=True)
            (out/'run.log').write_text(row['failure_message']+'\n')
            logging.exception('%s failed',row['video_id'])
            atomic_json(out/'failure.json',dict(video_id=row['video_id'],method=args.method,error=row['failure_message'],time=utc()))
        finally:
            row['processing_seconds']=float(row.get('processing_seconds',0) or 0)+time.monotonic()-begin
            summary=checkpoint(root,args.method,rows,segments)
            logging.info('%s %s %s',row['video_id'],row['processing_status'],row.get('failure_message',''))
            for handler in logging.getLogger().handlers:
                handler.flush()
            if number%10==0 or row['processing_status']=='failed_with_reason' or number==len(rows):
                elapsed=time.monotonic()-start
                print(f'{args.method} {number}/{len(rows)} completed={summary["completed"]} failed={summary["failed"]} '
                      f'elapsed={elapsed:.1f}s last={row["video_id"]} {row["failure_message"]}',flush=True)
            if getattr(model,'predictor',None) is not None:
                model.predictor.results=None
                model.predictor.batch=None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    summary=checkpoint(root,args.method,rows,segments)
    assert all(r['processing_status'] in TERMINAL for r in rows),'Nonterminal records remain; run is incomplete'
    summary.update(manifest_sha256=cfg['manifest_sha256'],config_sha256=cfg['config_sha256'],
                   session_wall_seconds=time.monotonic()-start,skipped_existing=skipped,finished_at=utc())
    atomic_json(root/'run_complete.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',type=Path,default=Path('artifacts/ev9v_full_v2_v3_comparison'))
    p.add_argument('--method',choices=['v2','v3'],required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--retry-failed',action='store_true')
    args=p.parse_args()
    # One lock for BOTH methods: never compete with each other on the GPU.
    lockpath=args.experiment/'logs/method_execution.lock'
    lockpath.parent.mkdir(parents=True,exist_ok=True)
    with lockpath.open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another v2/v3 method run already holds the experiment lock')
        run(args)


if __name__=='__main__':
    main()
