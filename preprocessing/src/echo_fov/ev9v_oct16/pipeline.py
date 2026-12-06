"""Resumable stage orchestration with a single-writer lock."""
import argparse
import fcntl
import gc
import json
import logging
import sys
import time
from pathlib import Path
from .analysis import analyze_video
from .audit import analysis_path, analysis_valid, load_analysis, audit_row, summaries
from .candidates import CandidateGenerator
from .config import load_config
from .manifest import discover, load_rows, manifest_path, write_rows
from .models import atomic_json, should_run
from .render import render_video, verify_video
from .review import link_review, sync_review, truth
from .subset import resolve_subset


def parser():
    p=argparse.ArgumentParser(description='EV9V Oct16: explicitly separated manifest/analyze/render/audit stages')
    p.add_argument('command',choices=['manifest','analyze','render','audit'])
    p.add_argument('--config',required=True)
    policy=p.add_mutually_exclusive_group()
    for flag in ('resume','force','retry-failed'): policy.add_argument('--'+flag,action='store_true')
    p.add_argument('--limit',type=int)
    p.add_argument('--video-id',action='append',default=[])
    p.add_argument('--subset-manifest',help='Frozen CSV of IDs or input paths; legacy IDs resolve by exact path')
    p.add_argument('--dry-run',action='store_true',help='Only inspect config/frozen manifest; no decoding, inference, or writes')
    mode=p.add_mutually_exclusive_group()
    for flag in ('analysis-only','render-only','audit-only'): mode.add_argument('--'+flag,action='store_true')
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    for selected,command in [(args.analysis_only,'analyze'),(args.render_only,'render'),(args.audit_only,'audit')]:
        if selected and args.command!=command: raise ValueError('Stage-only flag contradicts command')
    if args.limit is not None and args.limit<1: raise ValueError('--limit must be positive')
    cfg=load_config(args.config)
    if args.subset_manifest and (args.video_id or args.limit or args.command=='manifest'):
        raise ValueError('--subset-manifest cannot be combined with discovery, --video-id, or --limit')
    if args.dry_run:
        # Deliberately does not discover or probe an input directory.
        rows=[] if args.command=='manifest' else load_rows(cfg)
        if args.subset_manifest: args.video_id=resolve_subset(args.subset_manifest,rows)
        print(json.dumps(dict(command=args.command,manifest_rows=len(rows),limit=args.limit,
                              video_ids=args.video_id,action='plan_only_no_media_io'),indent=2))
        return 0
    root=Path(cfg['output_root'])
    for name in ('videos','masks','metadata','qc','manifests','logs','configs'): (root/name).mkdir(parents=True,exist_ok=True)
    for name in ('videos','qc','metadata'): (Path(cfg['review_root'])/name).mkdir(parents=True,exist_ok=True)
    with (root/'logs/pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        logging.basicConfig(level=cfg['logging_level'],format='%(asctime)s %(levelname)s %(message)s',
            handlers=[logging.FileHandler(root/'logs'/f'{args.command}.log'),logging.StreamHandler()],force=True)
        snapshot=root/'configs'/f"{cfg['config_sha256']}.json"
        atomic_json(snapshot,cfg)
        if args.command=='manifest':
            if args.limit or args.video_id: raise ValueError('Discovery always inventories the entire dataset')
            rows=discover(cfg); sync_review(rows,cfg)
            if len(rows)!=cfg['expected_video_count']: logging.warning('Expected %s videos, discovered %s',cfg['expected_video_count'],len(rows))
            return 0
        rows=load_rows(cfg)
        if args.subset_manifest:
            args.video_id=resolve_subset(args.subset_manifest,rows)
            logging.info('Frozen subset resolved: %s videos from %s',len(args.video_id),args.subset_manifest)
        unknown=set(args.video_id)-{r['video_id'] for r in rows}
        if unknown: raise ValueError('Unknown video IDs: '+','.join(sorted(unknown)))
        generator=CandidateGenerator(cfg) if args.command=='analyze' else None
        stage={'analyze':'analysis','render':'render','audit':'audit'}[args.command]
        key=stage+'_status'; attempted=0
        for row in rows:
            if args.video_id and row['video_id'] not in args.video_id: continue
            if args.limit is not None and attempted>=args.limit: break
            valid=False
            if row[key]=='complete' and (args.resume or args.retry_failed):
                try:
                    if stage=='analysis': valid=analysis_valid(row,cfg)
                    elif stage=='render': audit_row(row,cfg); valid=True
                    else: audit_row(row,cfg); valid=True
                except Exception: valid=False
            # Audits recheck by default; other stages require an explicit rerun policy.
            if stage!='audit' or args.resume or args.retry_failed:
                if not should_run(row[key],resume=args.resume,force=args.force,retry_failed=args.retry_failed,valid=valid): continue
            attempted+=1; started=time.monotonic()
            row[key]='running'
            if stage=='analysis': row.update(render_status='pending',audit_status='pending')
            elif stage=='render': row['audit_status']='pending'
            write_rows(manifest_path(cfg),rows)
            try:
                if stage=='analysis':
                    if not row['sampled_frame_indices']: raise ValueError('Frozen metadata unavailable; create corrected inventory in a new output root')
                    analyze_video(row,cfg,generator)
                    load_analysis(row,cfg)
                elif stage=='render':
                    if row['analysis_status']!='complete': raise ValueError('Analysis is not complete')
                    meta,masks=load_analysis(row,cfg)
                    render_video(row,meta,masks,cfg)
                    if truth(row['review_required']): link_review(row,cfg)
                    del masks,meta
                else:
                    audit_row(row,cfg)
                row[key]='complete'; row['warning_message']=''
                logging.info('%s %s complete',row['video_id'],stage)
            except Exception as exc:
                row[key]='failed'; row['warning_message']=f'{stage}: {type(exc).__name__}: {exc}'
                if stage=='analysis':
                    row.update(review_required=True,review_reason='ANALYSIS_FAILURE',selected_geometry='unknown',
                               render_status='blocked',audit_status='pending')
                atomic_json(root/'metadata'/f"{row['video_id']}.{stage}.failure.json",dict(row))
                if truth(row['review_required']):
                    suffix='.json' if stage=='analysis' else f'.{stage}.failure.json'
                    atomic_json(Path(cfg['review_root'])/'metadata'/(row['video_id']+suffix),dict(row))
                logging.exception('%s %s failed',row['video_id'],stage)
            finally:
                if stage in {'analysis','render'}: row[stage+'_time_seconds']=round(time.monotonic()-started,3)
                write_rows(manifest_path(cfg),rows); sync_review(rows,cfg)
                for handler in logging.getLogger().handlers: handler.flush()
                gc.collect()
                if 'torch' in sys.modules:
                    torch=sys.modules['torch']
                    if torch.cuda.is_available(): torch.cuda.empty_cache()
        message=summaries(rows,cfg)
        if message: logging.warning(message)
        if stage=='audit': return 1 if message else 0
        return int(any(r[key]=='failed' for r in rows))
