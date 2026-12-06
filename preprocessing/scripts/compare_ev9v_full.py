"""Compare both frozen full runs; no inference or modification of method outputs."""
import argparse
from collections import Counter, defaultdict
import json
import logging
import math
import random
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from ev9v_full_common import (read_csv, write_csv, atomic_json, sha256, load_manifest,
    video_dir, mask_at, mask_metrics, overlay, panel, iou, TERMINAL)
from run_fastsam_full import load_run


def truth(value):
    return str(value).lower()=='true'


def compare_masks(a,b):
    if a.shape!=b.shape:
        raise ValueError('Masks must align in original frame coordinates')
    union=int((a|b).sum())
    return dict(final_mask_iou=float((a&b).sum()/max(1,union)),
        mask_area_difference=float(b.mean()-a.mean()),
        v2_pixels_not_in_v3=int((a&~b).sum()),v3_pixels_not_in_v2=int((b&~a).sum()),
        disagreement_fraction=float((a^b).sum()/max(1,union)))


def aligned_intervals(segments_a,segments_b,total_frames):
    changes={0,total_frames}
    for s in segments_a+segments_b:
        changes.update([int(s['start_frame']),int(s['end_frame_exclusive'])])
    values=sorted(changes)
    if values[0]!=0 or values[-1]!=total_frames:
        raise ValueError('Segment bounds differ from original video length')
    return list(zip(values[:-1],values[1:]))


def verify_artifacts(out,row,cfg):
    """Recheck checksums of all required outputs after initial full decode checks."""
    marker=json.loads((out/'completion.json').read_text())
    assert marker['video_id']==row['video_id']
    assert marker['config_sha256']==cfg['config_sha256'] and marker['manifest_sha256']==cfg['manifest_sha256']
    for relative,digest in marker['files'].items():
        assert sha256(out/relative)==digest, f'Output changed: {out/relative}'


def compare_video(row,statuses,experiment,configs):
    item=dict(video_id=row['video_id'],relative_path=row['relative_path'],view=row['view_label'],
              duration=float(row['duration'] or 0),frame_count=int(row['frame_count'] or 0))
    folders={m:video_dir(experiment/m,row) for m in ['v2','v3']}
    qualities,segments={},{}
    for method in ['v2','v3']:
        status=statuses[method][row['video_id']]
        item[method+'_processing_status']=status['processing_status']
        item[method+'_failure_message']=status.get('failure_message','')
        if status['processing_status']=='completed':
            verify_artifacts(folders[method],row,configs[method])
            qualities[method]=json.loads((folders[method]/'quality.json').read_text())
            segments[method]=read_csv(folders[method]/'segment_summary.csv')
            q=qualities[method]
            item.update({method+'_'+key:q[key] for key in ['mask_area_ratio','dynamic_coverage','static_content_coverage',
                'depth_scale_leakage','upper_right_ui_leakage','interface_leakage','fallback_status',
                'fastsam_evidence_used','native_temporal_iou','no_candidate_fraction','low_quality']})
            item[method+'_number_of_segments']=len(segments[method])
            item[method+'_temporal_stability']=1-q['final_temporal_instability']
    if len(qualities)!=2:
        item['QC_flag']='processing_failure'
        return item
    # Both masks are scored against the SAME full-video evidence and UI maps.
    with np.load(folders['v2']/'evaluation/evidence.npz') as data:
        shared={k:data[k] for k in data.files}
    with np.load(folders['v3']/'evaluation/evidence.npz') as other:
        assert all(np.array_equal(v,other[k]) for k,v in shared.items()),'Evaluation evidence differs between methods'
    rois={k:shared[k] for k in ['interface','depth_scale','upper_right_ui']}
    values,weights=[],[]
    for start,end in aligned_intervals(segments['v2'],segments['v3'],int(row['frame_count'])):
        masks={m:mask_at(folders[m],segments[m],start) for m in ['v2','v3']}
        assert masks['v2'].shape==(int(row['height']),int(row['width']))
        result=compare_masks(masks['v2'],masks['v3'])
        for method,mask in masks.items():
            result.update({method+'_'+k:v for k,v in mask_metrics(mask,shared,rois).items()})
        values.append(result)
        weights.append(end-start)
    for key in values[0]:
        item[key]=float(np.average([v[key] for v in values],weights=weights))
    item['segment_count_difference']=len(segments['v3'])-len(segments['v2'])
    item['fallback_disagreement']=qualities['v2']['fallback_status']!=qualities['v3']['fallback_status']
    flags=[]
    if item['disagreement_fraction']>.2:
        flags.append('high_disagreement')
    if item['mask_area_difference']<-.08:
        flags.append('v3_substantially_smaller')
    if item['mask_area_difference']>.08:
        flags.append('v3_substantially_larger')
    if min(item['v2_dynamic_coverage'],item['v3_dynamic_coverage'])<.9:
        flags.append('low_dynamic_coverage')
    if max(item['v2_interface_leakage'],item['v3_interface_leakage'])>20:
        flags.append('interface_roi_leakage')
    if item['fallback_disagreement']:
        flags.append('fallback_disagreement')
    if item['segment_count_difference']:
        flags.append('segment_count_difference')
    item['QC_flag']=';'.join(flags) or 'routine_review'
    return item


NUMERIC=['mask_area_ratio','dynamic_coverage','static_content_coverage','interface_leakage',
         'depth_scale_leakage','upper_right_ui_leakage','temporal_stability','number_of_segments','native_temporal_iou']


def distribution(values):
    data=np.asarray([float(x) for x in values if x is not None and x!=''],float)
    data=data[np.isfinite(data)]
    if not len(data):
        return dict(n=0,mean='',median='',q25='',q75='',iqr='',p05='',p95='')
    p05,q25,median,q75,p95=np.percentile(data,[5,25,50,75,95])
    return dict(n=len(data),mean=float(data.mean()),median=float(median),q25=float(q25),q75=float(q75),
                iqr=float(q75-q25),p05=float(p05),p95=float(p95))


def summarize(rows):
    groups={'ALL':rows}
    for view in sorted({r['view'] for r in rows}):
        groups[view or 'UNKNOWN']=[r for r in rows if r['view']==view]
    stats=[]
    for group,items in groups.items():
        for method in ['v2','v3']:
            good=[r for r in items if r[method+'_processing_status']=='completed']
            for name,value in [('completed_count',len(good)),('failed_count',len(items)-len(good)),
                ('fallback_count',sum(truth(r.get(method+'_fallback_status',False)) for r in good))]:
                stats.append(dict(group=group,method=method,metric=name,n=len(items),value=value))
            for name in NUMERIC:
                stats.append(dict(group=group,method=method,metric=name,
                    **distribution([r.get(method+'_'+name) for r in good])))
            stats.append(dict(group=group,method=method,metric='fallback_frequency',
                **distribution([int(truth(r.get(method+'_fallback_status',False))) for r in good])))
        paired=[r for r in items if 'final_mask_iou' in r]
        for name in ['final_mask_iou','disagreement_fraction','mask_area_difference','v2_pixels_not_in_v3',
                     'v3_pixels_not_in_v2','segment_count_difference']:
            stats.append(dict(group=group,method='paired',metric=name,**distribution([r[name] for r in paired])))
    return stats


def select_review(rows,size=100,seed=325):
    """Round-robin quotas avoid one ranking consuming the entire review budget."""
    paired=[r for r in rows if 'final_mask_iou' in r]
    rankings={
        'highest_disagreement':sorted(paired,key=lambda r:r['disagreement_fraction'],reverse=True),
        'largest_v2_relative_to_v3':sorted(paired,key=lambda r:r['mask_area_difference']),
        'largest_v3_relative_to_v2':sorted([r for r in paired if r['mask_area_difference']>0],key=lambda r:r['mask_area_difference'],reverse=True),
        'lowest_v2_dynamic_coverage':sorted(paired,key=lambda r:r['v2_dynamic_coverage']),
        'lowest_v3_dynamic_coverage':sorted(paired,key=lambda r:r['v3_dynamic_coverage']),
        'highest_v2_ui_leakage':sorted(paired,key=lambda r:r['v2_interface_leakage'],reverse=True),
        'highest_v3_ui_leakage':sorted(paired,key=lambda r:r['v3_interface_leakage'],reverse=True),
        'v2_failure':[r for r in rows if r['v2_processing_status']!='completed'],
        'v3_failure':[r for r in rows if r['v3_processing_status']!='completed'],
        'fallback_disagreement':[r for r in paired if r['fallback_disagreement']],
        'segment_count_difference':sorted([r for r in paired if r['segment_count_difference']],
            key=lambda r:abs(r['segment_count_difference']),reverse=True)}
    rng=random.Random(seed)
    selected={}
    def add(row,reason):
        if row['video_id'] not in selected:
            selected[row['video_id']]=dict(row,selection_reasons=[],human_review_category='',notes='')
        if reason not in selected[row['video_id']]['selection_reasons']:
            selected[row['video_id']]['selection_reasons'].append(reason)
    # Ensure a fixed-seed representative from each class, including less common views.
    for view in sorted({r['view'] for r in rows}):
        group=[r for r in rows if r['view']==view]
        if len(selected)<size:
            add(rng.choice(group),'representative_view_'+(view or 'UNKNOWN'))
    positions={k:0 for k in rankings}
    while len(selected)<min(size,len(rows)):
        progress=False
        for reason,group in rankings.items():
            while positions[reason]<len(group):
                row=group[positions[reason]]
                positions[reason]+=1
                existed=row['video_id'] in selected
                add(row,reason)
                if not existed:
                    progress=True
                    break
            if len(selected)>=size:
                break
        if not progress:
            break
    if len(selected)<min(size,len(rows)):
        remaining=[r for r in rows if r['video_id'] not in selected]
        rng.shuffle(remaining)
        for row in remaining[:size-len(selected)]:
            add(row,'fixed_seed_random')
    result=[]
    for n,entry in enumerate(selected.values(),1):
        entry['selection_reasons']=';'.join(entry['selection_reasons'])
        result.append(dict(review_index=n,**entry))
    return result


def load_representative(input_path,index):
    cap=cv2.VideoCapture(input_path)
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES,index)
        ok,frame=cap.read()
        if not ok:
            raise IOError(f'Cannot read representative frame {index}')
        return frame
    finally:
        cap.release()


def qc_sheet(item,row,experiment,output):
    index=int(row['frame_count'])//2 if row.get('frame_count') else 0
    frame=load_representative(row['absolute_input_path'],index)
    masks={}
    for method in ['v2','v3']:
        if item[method+'_processing_status']=='completed':
            folder=video_dir(experiment/method,row)
            masks[method]=mask_at(folder,read_csv(folder/'segment_summary.csv'),index)
        else:
            masks[method]=np.zeros(frame.shape[:2],bool)
    a,b=masks['v2'],masks['v3']
    def filled(mask):
        return cv2.cvtColor(mask.astype('uint8')*255,cv2.COLOR_GRAY2BGR)
    panels=[panel(frame,'Original'),panel(overlay(frame,a),'V2 boundary' if item['v2_processing_status']=='completed' else 'V2 FAILED: no mask'),panel(filled(a),'V2 mask'),
            panel(frame*a[...,None],'V2 masked'),panel(overlay(frame,b),'V3 boundary'),panel(filled(b),'V3 mask'),
            panel(frame*b[...,None],'V3 masked'),panel(filled(a&~b),'V2 only'),panel(filled(b&~a),'V3 only'),
            panel(filled(a&b),'Intersection')]
    values=compare_masks(a,b)
    title=np.zeros((95,1600,3),np.uint8)
    agreement=(f'IoU={values["final_mask_iou"]:.3f}, disagreement={values["disagreement_fraction"]:.3f} (representative frame)'
               if all(item[m+'_processing_status']=='completed' for m in ['v2','v3']) else
               'IoU and disagreement unavailable: at least one method failed; blank mask panels mean no output.')
    labels=[f'{row["video_id"]} | {row["view_label"]} | frame {index} | {row["relative_path"]}',
        agreement,
        f'UI leakage v2={item.get("v2_interface_leakage","NA")} v3={item.get("v3_interface_leakage","NA")}; '
        f'depth v2={item.get("v2_depth_scale_leakage","NA")} v3={item.get("v3_depth_scale_leakage","NA")}',
        f'Fallback v2={item.get("v2_fallback_status","NA")} v3={item.get("v3_fallback_status","NA")}; '
        f'status v2={item["v2_processing_status"]} v3={item["v3_processing_status"]}']
    for y,text in enumerate(labels):
        cv2.putText(title,text,(8,19+y*22),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1)
    image=np.vstack([title,np.hstack(panels[:5]),np.hstack(panels[5:])])
    output.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(output),image):
        raise IOError(f'Cannot save {output}')


def figures(rows,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out.mkdir(parents=True,exist_ok=True)
    paired=[r for r in rows if 'final_mask_iou' in r]
    plt.rcParams.update({'figure.dpi':140,'axes.spines.top':False,'axes.spines.right':False})
    for key,title in [('final_mask_iou','V2/V3 final-mask agreement'),('disagreement_fraction','V2/V3 disagreement')]:
        fig,ax=plt.subplots(figsize=(7,4))
        ax.hist([r[key] for r in paired],bins=40,color='#3977a8')
        ax.set(xlabel='Mask IoU' if key=='final_mask_iou' else 'XOR / union',ylabel='Videos',title=title)
        fig.tight_layout(); fig.savefig(out/f'{key}_distribution.png'); plt.close(fig)
    for metric,title in [('mask_area_ratio','Mask area / frame area'),('dynamic_coverage','Dynamic evidence coverage'),
        ('interface_leakage','Interface leakage proxy (pixels)'),('depth_scale_leakage','Depth-scale leakage proxy (pixels)')]:
        fig,ax=plt.subplots(figsize=(5.5,5))
        x=np.array([r['v2_'+metric] for r in paired]); y=np.array([r['v3_'+metric] for r in paired])
        ax.scatter(x,y,s=7,alpha=.22,rasterized=True)
        high=max(float(x.max(initial=0)),float(y.max(initial=0)),.01)
        ax.plot([0,high],[0,high],color='gray',linewidth=1,linestyle='--')
        ax.set(xlabel='V2',ylabel='V3',title=title)
        fig.tight_layout(); fig.savefig(out/f'{metric}_scatter.png'); plt.close(fig)
    views=sorted({r['view'] for r in paired})
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for ax,metric,title in zip(axes.flat,['final_mask_iou','disagreement_fraction','mask_area_difference','v3_dynamic_coverage'],
                              ['Mask IoU by view','Disagreement by view','V3 minus V2 area ratio by view','V3 dynamic coverage by view']):
        ax.boxplot([[r[metric] for r in paired if r['view']==v] for v in views],tick_labels=views,showfliers=False)
        ax.tick_params(axis='x',rotation=45); ax.set_title(title)
    fig.tight_layout(); fig.savefig(out/'metrics_by_view.png'); plt.close(fig)
    for kind in ['failure','fallback']:
        counts=[]
        for method in ['v2','v3']:
            counts.append(sum(r[method+'_processing_status']!='completed' for r in rows) if kind=='failure' else
                          sum(truth(r.get(method+'_fallback_status',False)) for r in rows))
        fig,ax=plt.subplots(figsize=(5,4)); ax.bar(['V2','V3'],counts,color=['#3977a8','#e4944d'])
        ax.set(ylabel='Videos',title=f'{kind.title()} counts by method')
        for i,count in enumerate(counts): ax.text(i,count,str(count),ha='center',va='bottom')
        fig.tight_layout(); fig.savefig(out/f'{kind}_counts.png'); plt.close(fig)


def report(experiment,rows,stats,review,elapsed):
    out=experiment/'comparison'
    paired=[r for r in rows if 'final_mask_iou' in r]
    summary=dict(discovered=len(rows),paired_valid=len(paired),manual_review_count=len(review),
        missing_v2=0,missing_v3=0,comparison_seconds=elapsed,
        mask_iou=distribution([r['final_mask_iou'] for r in paired]),
        disagreement=distribution([r['disagreement_fraction'] for r in paired]),
        v3_smaller_count=sum(r['mask_area_difference']<0 for r in paired),
        v3_larger_count=sum(r['mask_area_difference']>0 for r in paired),
        segment_count_difference_cases=sum(r['segment_count_difference']!=0 for r in paired),
        fallback_disagreement_cases=sum(r['fallback_disagreement'] for r in paired))
    for method in ['v2','v3']:
        finished=json.loads((experiment/method/'run_complete.json').read_text())
        summary[method+'_completed']=sum(r[method+'_processing_status']=='completed' for r in rows)
        summary[method+'_failed']=len(rows)-summary[method+'_completed']
        summary[method+'_processing_seconds']=finished['total_processing_seconds']
        summary[method+'_session_wall_seconds']=finished['session_wall_seconds']
    byview=[]
    for view in sorted({r['view'] for r in paired}):
        group=[r for r in paired if r['view']==view]
        byview.append(dict(view=view,**distribution([r['disagreement_fraction'] for r in group])))
    summary['view_disagreement_rank']=sorted(byview,key=lambda r:r['mean'],reverse=True)
    summary['mean_paired_changes']={key:float(np.mean([r['v3_'+key]-r['v2_'+key] for r in paired]))
        for key in ['mask_area_ratio','dynamic_coverage','static_content_coverage','interface_leakage','depth_scale_leakage','upper_right_ui_leakage']}
    summary['outputs_separate']=True
    # No writes to any historical pilot during the experiment or comparison.
    before=json.loads((experiment/'configs/preserved_pilot_checksums.json').read_text())
    for root,files in before.items():
        current={p.relative_to(root).as_posix():sha256(p) for p in Path(root).rglob('*') if p.is_file()}
        assert current==files,f'Historical pilot changed: {root}'
    summary['previous_pilots_unchanged']=True
    atomic_json(out/'final_accounting.json',summary)
    lines=['# EV9V full V2–V3 comparison','',
        'This experiment compares heuristic masks. Neither method has been validated against manually annotated fan boundaries.','',
        f'All {len(rows):,} shared-manifest videos are accounted for by both methods. Paired valid outputs: {len(paired):,}.',
        f'V2: {summary["v2_completed"]:,} completed, {summary["v2_failed"]:,} failed. V3: {summary["v3_completed"]:,} completed, {summary["v3_failed"]:,} failed.',
        f'V2 processing time: {summary["v2_processing_seconds"]/3600:.2f} hours; V3: {summary["v3_processing_seconds"]/3600:.2f} hours.',
        f'Prioritized manual-review subset: {len(review)} videos. All failures also remain in the method-level failure CSVs.','',
        '## Overall paired measurements','',
        '| Metric | V2 mean | V3 mean | V2 median | V3 median |',
        '|---|---:|---:|---:|---:|']
    for key in NUMERIC:
        a=distribution([r['v2_'+key] for r in paired]); b=distribution([r['v3_'+key] for r in paired])
        lines.append(f'| {key} | {a["mean"]:.5f} | {b["mean"]:.5f} | {a["median"]:.5f} | {b["median"]:.5f} |')
    lines.extend(['',f'Final-mask IoU: mean {summary["mask_iou"]["mean"]:.4f}, median {summary["mask_iou"]["median"]:.4f}, IQR {summary["mask_iou"]["iqr"]:.4f}, P05 {summary["mask_iou"]["p05"]:.4f}, P95 {summary["mask_iou"]["p95"]:.4f}.',
        f'Disagreement fraction: mean {summary["disagreement"]["mean"]:.4f}, median {summary["disagreement"]["median"]:.4f}, IQR {summary["disagreement"]["iqr"]:.4f}, P05 {summary["disagreement"]["p05"]:.4f}, P95 {summary["disagreement"]["p95"]:.4f}.',
        f'V3 has smaller masks in {summary["v3_smaller_count"]} paired cases and larger masks in {summary["v3_larger_count"]}. Segment counts differ in {summary["segment_count_difference_cases"]} cases.','',
        '## Disagreement by view','', '| View | Paired videos | Mean | Median | IQR | P05 | P95 |','|---|---:|---:|---:|---:|---:|---:|'])
    for v in summary['view_disagreement_rank']:
        lines.append(f'| {v["view"]} | {v["n"]} | {v["mean"]:.4f} | {v["median"]:.4f} | {v["iqr"]:.4f} | {v["p05"]:.4f} | {v["p95"]:.4f} |')
    lines.extend(['','## Definitions and limits','',
        'Per-video paired metrics are weighted by original frame counts across the union of both methods’ segment boundaries. No resizing is used to align masks. Disagreement is XOR area divided by union area; area difference is V3 minus V2 as a fraction of the original frame.',
        'Dynamic/static coverage uses identical full-video v3-style evidence maps for both methods, including their static UI exclusion. These measures weight bright/moving tissue strongly and cannot establish preservation of dark acquisition-field pixels. They are evaluation-only for V2 and do not influence its geometry or scoring.',
        'UI leakage is the number of retained persistent-visible pixels within fixed EV9V layout ROIs. Depth: x=91.5–97%, y=10–96%; upper-right: x=69–91%, y=12–31%; union adds left text, header and footer. These ROIs can intersect tissue and miss UI elsewhere. Values are heuristic retained-pixel counts, not annotated segmentation errors.',
        'Temporal stability is one minus mean adjacent-sampled-frame final-mask IoU loss. A fixed mask has stability 1 by construction. Native temporal IoU is reported separately: V2 compares selected FastSAM masks to raw consensus, while V3 compares raw image-boundary masks to median boundaries; those native scores have different meanings.',
        'V2 fallback means fewer than three accepted FastSAM masks, retaining geometry. V3 has no geometry fallback; image-boundary-only operation is normal, recorded separately as no FastSAM evidence used.',
        'V2 uses the retained geometry module whose source hash matches the v2 pilot. Its overwritten runner was reconstructed; all saved pilot base masks, final masks and candidate paths replay identically. Exact historical behavior for unseen layout changes cannot be established without the old runner checkpoint.',
        'Summary CSV contains overall and per-view mean, median, quartiles, IQR and 5th/95th percentiles. Completion describes output integrity, not semantic mask correctness. Human review fields are intentionally blank.','',
        '## Execution commands','', '```bash',
        '.venv/bin/python scripts/run_fastsam_full.py --experiment artifacts/ev9v_full_v2_v3_comparison --method v2 --resume',
        '.venv/bin/python scripts/run_fastsam_full.py --experiment artifacts/ev9v_full_v2_v3_comparison --method v3 --resume',
        '.venv/bin/python scripts/compare_ev9v_full.py --experiment artifacts/ev9v_full_v2_v3_comparison',
        '```','', 'The two methods ran sequentially. Outputs are isolated in v2/, v3/ and comparison/. Historical v1/v2/v3 pilot trees were checksum-verified unchanged.'])
    (out/'v2_vs_v3_summary.md').write_text('\n'.join(lines)+'\n')
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',type=Path,default=Path('artifacts/ev9v_full_v2_v3_comparison'))
    p.add_argument('--review-size',type=int,default=100)
    args=p.parse_args()
    experiment=args.experiment.resolve(); out=experiment/'comparison'; out.mkdir(exist_ok=True)
    logging.basicConfig(filename=experiment/'logs/comparison.log',level=logging.INFO,format='%(asctime)s %(message)s',force=True)
    start=time.monotonic(); configs={}; statuses={}
    for method in ['v2','v3']:
        configs[method],manifest=load_run(experiment,method)
        complete=json.loads((experiment/method/'run_complete.json').read_text())
        assert complete['pending']==0 and complete['manifest_sha256']==configs[method]['manifest_sha256']
        values=read_csv(experiment/method/f'{method}_video_status.csv')
        assert [r['video_id'] for r in values]==[r['video_id'] for r in manifest]
        assert all(r['processing_status'] in TERMINAL for r in values)
        statuses[method]={r['video_id']:r for r in values}
    rows=[]
    for n,row in enumerate(manifest,1):
        item=compare_video(row,statuses,experiment,configs)
        rows.append(item)
        if n%100==0 or n==len(manifest):
            write_csv(out/'v2_vs_v3_per_video.csv',rows)
            logging.info('Compared %s/%s',n,len(manifest)); print(f'Compared {n}/{len(manifest)}',flush=True)
    stats=summarize(rows); write_csv(out/'v2_vs_v3_summary.csv',stats)
    review=select_review(rows,args.review_size)
    oldpath=out/'manual_review_priority.csv'
    existing={r['video_id']:r for r in read_csv(oldpath)} if oldpath.exists() else {}
    for r in review:
        for field in ['human_review_category','notes']:
            r[field]=existing.get(r['video_id'],{}).get(field,'')
    write_csv(oldpath,review)
    byid={r['video_id']:r for r in manifest}; qc_failures=[]
    for item in review:
        try:
            qc_sheet(item,byid[item['video_id']],experiment,out/'qc'/f'{item["video_id"]}.png')
        except Exception as exc:
            qc_failures.append(dict(video_id=item['video_id'],error=f'{type(exc).__name__}: {exc}'))
            logging.exception('QC failed for %s',item['video_id'])
    write_csv(out/'qc_failures.csv',qc_failures)
    figures(rows,out/'figures')
    summary=report(experiment,rows,stats,review,time.monotonic()-start)
    atomic_json(out/'comparison_provenance.json',dict(script_sha256=sha256(__file__),seed=325,
        shared_manifest_sha256=configs['v2']['manifest_sha256'],review_size=len(review),qc_failures=len(qc_failures)))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
