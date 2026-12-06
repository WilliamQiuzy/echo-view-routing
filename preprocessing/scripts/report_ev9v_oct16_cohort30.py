"""Frozen-cohort reporting and QC assembly; never selects new videos or runs inference."""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from echo_fov.ev9v_oct16.config import load_config
from echo_fov.ev9v_oct16.manifest import load_rows,write_rows
from echo_fov.ev9v_oct16.models import atomic_json,digest
from echo_fov.ev9v_oct16.subset import resolve_subset
from echo_fov.ev9v_oct16.review import fit_panel_image,save_image


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=['prepare','report'])
    args=parser.parse_args()
    cfg=load_config(ROOT/'configs/ev9v_oct16.yaml'); root=Path(cfg['output_root'])
    folder=root/'logs/validation30'; folder.mkdir(parents=True,exist_ok=True)
    manifest=ROOT/'oct14-sam3-ablation-test/manifests/sam3_ablation_30_manifest.csv'
    all_rows=load_rows(cfg); ids=resolve_subset(manifest,all_rows)
    if len(ids)!=30: raise ValueError('Expected exactly the frozen 30 videos')
    by_id={r['video_id']:r for r in all_rows}
    previous=list(csv.DictReader(manifest.open()))
    rows=[by_id[i] for i in ids]
    sources=['configs/ev9v_oct16.yaml','src/echo_fov/fastsam_geometry.py','src/echo_fov/dynamic_pixels.py']
    sources += ['src/echo_fov/ev9v_oct16/'+name+'.py' for name in ['candidates','dynamic','prompts','geometry','masking','temporal','crop','render']]
    hashes={p:digest(ROOT/p) for p in sources}
    if args.stage=='prepare':
        baseline={}
        for r in rows:
            path=root/'metadata'/(r['video_id']+'.json')
            if path.exists():
                meta=json.loads(path.read_text())
                baseline[r['video_id']]=dict(crop=meta['crop'],masks=[digest(s['mask_path']) for s in meta['segments']])
        atomic_json(folder/'baseline.json',dict(frozen_manifest_sha256=digest(manifest),unchanged_method_sources=hashes,
            original_smoke_outputs=baseline,video_ids=ids,noncohort_statuses={r['video_id']:[r[k] for k in ['analysis_status','render_status','audit_status']] for r in all_rows if r['video_id'] not in ids}))
        print('Saved frozen 30 identities, method hashes, smoke masks/crops, and 5,108 out-of-cohort statuses')
        return
    baseline=json.loads((folder/'baseline.json').read_text())
    if baseline['unchanged_method_sources']!=hashes or baseline['frozen_manifest_sha256']!=digest(manifest):
        raise ValueError('Frozen method or cohort changed')
    for r in all_rows:
        if r['video_id'] not in ids and [r[k] for k in ['analysis_status','render_status','audit_status']]!=baseline['noncohort_statuses'][r['video_id']]:
            raise ValueError('Out-of-cohort status changed')
    records=[]; smoke_identical={}
    for old,row in zip(previous,rows):
        meta=json.loads((root/'metadata'/(row['video_id']+'.json')).read_text())
        diag=meta['components']; crop=meta['crop']; comp=crop['crop_size_original_pixels']
        record=dict(experiment_index=int(old['experiment_index']),video_id=row['video_id'],legacy_video_id=old['video_id'],
            view=row['view_label'],frame_count=int(row['frame_count']),duration_seconds=float(row['duration_seconds']),
            selected_geometry=row['selected_geometry'],geometry_score=float(row['geometry_score']),
            second_best_geometry=row['second_best_geometry'],geometry_score_margin=float(row['geometry_score_margin']) if row['geometry_score_margin'] else None,
            number_of_segments=int(row['number_of_segments']),
            **{k:diag[k] for k in ['connected_component_count','largest_component_area','second_largest_component_area',
                'detached_component_area','detached_component_fraction','detached_component_present','meaningful_detached_component',
                'detached_component_affects_crop_bbox','detached_components_change_video_crop','mask_area_ratio']},
            regular_fan=row['regular_fan'],review_required=row['review_required'],review_reason=row['review_reason'],fallback_source=row['fallback_source'],
            crop_size_original_pixels=comp,crop_center_x=crop['crop_center_x'],crop_center_y=crop['crop_center_y'],
            padding_required=any(crop['pad_'+k]>0 for k in ['top','bottom','left','right']),
            analysis_time_seconds=float(row['analysis_time_seconds']),render_time_seconds=float(row['render_time_seconds']),
            analysis_status=row['analysis_status'],render_status=row['render_status'],technical_audit_status=row['audit_status'],
            sampled_frames=len(meta['sampled_frame_indices']),output_size='224x224',
            comparison_crop_size=diag['largest_components_only_crop_comparison']['crop_size_original_pixels'],
            comparison_crop_center_x=diag['largest_components_only_crop_comparison']['crop_center_x'],
            comparison_crop_center_y=diag['largest_components_only_crop_comparison']['crop_center_y'])
        if row['video_id'] in baseline['original_smoke_outputs']:
            before=baseline['original_smoke_outputs'][row['video_id']]
            smoke_identical[row['video_id']]=dict(masks_identical=before['masks']==[digest(s['mask_path']) for s in meta['segments']],crop_identical=before['crop']==crop)
        sheet=cv2.imread(str(root/'qc'/(row['video_id']+'_detailed.jpg')))
        if sheet is None: raise ValueError('Missing detailed QC')
        cap=cv2.VideoCapture(row['output_path'])
        try:
            for panel_index,pos in enumerate(sorted({0,len(meta['sampled_frame_indices'])//2,len(meta['sampled_frame_indices'])-1})):
                frame_index=meta['sampled_frame_indices'][pos]
                cap.set(cv2.CAP_PROP_POS_FRAMES,frame_index); ok,frame=cap.read()
                if not ok or frame.shape[:2]!=(224,224): raise ValueError('Encoded frame missing/invalid')
                sheet[panel_index*290:panel_index*290+240,-320:]=fit_panel_image(frame)
        finally: cap.release()
        name=f"{int(old['experiment_index']):02d}_{row['video_id']}.jpg"
        save_image(folder/'qc'/name,sheet)
        # A compact middle-frame sheet for direct visual review; all temporal
        # representatives remain in the full contact sheet above.
        middle=sheet[290:580]
        tiles=[middle[:,i*320:(i+1)*320] for i in range(7)]
        canvas=np.zeros((870,960,3),np.uint8)
        for i,tile in enumerate(tiles): canvas[(i//3)*290:(i//3+1)*290,(i%3)*320:(i%3+1)*320]=tile
        # Fill the remaining panels with first/last encoded outputs.
        canvas[580:870,320:640]=sheet[0:290,-320:]
        canvas[580:870,640:960]=sheet[580:870,-320:]
        save_image(folder/'compact_qc'/name,canvas)
        record['qc_path']=str(folder/'qc'/name); records.append(record)
    write_rows(folder/'per_video.csv',records,list(records[0]))
    summary=dict(cohort_count=len(rows),completed=sum(r['analysis_status']=='complete' and r['render_status']=='complete' for r in rows),
        technical_audit_pass_count=sum(r['audit_status']=='complete' for r in rows),
        geometry_counts={k:sum(r['selected_geometry']==k for r in rows) for k in ['sector','truncated_sector','trapezoid','rectangle','square','unknown']},
        automatic_review_required=sum(r['review_required']=='True' for r in rows),
        detached_component_count=sum(r['detached_component_present'] for r in records),
        meaningful_detached_component_count=sum(r['meaningful_detached_component'] for r in records),
        fallback_count=sum(bool(r['fallback_source']) for r in rows),
        analysis_failures=sum(r['analysis_status']=='failed' for r in rows),render_failures=sum(r['render_status']=='failed' for r in rows),audit_failures=sum(r['audit_status']=='failed' for r in rows),
        median_analysis_seconds=float(np.median([r['analysis_time_seconds'] for r in records])),
        median_render_seconds=float(np.median([r['render_time_seconds'] for r in records])),
        total_analysis_seconds=sum(r['analysis_time_seconds'] for r in records),total_render_seconds=sum(r['render_time_seconds'] for r in records),
        total_sampled_fastsam_frames=sum(r['sampled_frames'] for r in records),total_original_frames_rendered=sum(r['frame_count'] for r in records),
        smoke_outputs_unchanged=smoke_identical,method_sources_unchanged=True,noncohort_statuses_unchanged=True)
    atomic_json(folder/'technical_summary.json',summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
