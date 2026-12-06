"""Read-only validation of runtime manifests; writes reports, never runs inference."""
import argparse
import csv
import json
import sys
import subprocess
from collections import Counter
from pathlib import Path
import numpy as np
import cv2

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from echo_fov.ev9v_oct16.config import load_config
from echo_fov.ev9v_oct16.manifest import load_rows, write_rows
from echo_fov.ev9v_oct16.models import atomic_json
from echo_fov.ev9v_oct16.sampling import sample_indices
from echo_fov.ev9v_oct16.subset import resolve_subset


def distribution(values):
    return dict(zip(['min','p25','median','p75','p95','max'],map(float,np.percentile(values,[0,25,50,75,95,100])))) if values else {}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['manifest','results'])
    args=p.parse_args()
    cfg=load_config(ROOT/'configs/ev9v_oct16.yaml')
    rows=load_rows(cfg)
    folder=Path(cfg['output_root'])/'logs/validation'
    folder.mkdir(parents=True,exist_ok=True)
    with (ROOT/'oct14-sam3-ablation-test/manifests/sam3_ablation_30_manifest.csv').open() as stream:
        previous=list(csv.DictReader(stream))
    ids=resolve_subset(ROOT/'oct14-sam3-ablation-test/manifests/sam3_ablation_30_manifest.csv',rows)
    if len(ids)!=30: raise ValueError('Frozen validation set must contain exactly 30 unique inputs')
    by_id={r['video_id']:r for r in rows}
    mapping=[dict(experiment_index=old['experiment_index'],legacy_video_id=old['video_id'],
                  video_id=new,relative_input_path=by_id[new]['relative_input_path'],input_path=by_id[new]['input_path'])
             for old,new in zip(previous,ids)]
    write_rows(folder/'frozen30_mapping.csv',mapping,list(mapping[0]))
    smoke=[r for r in mapping if r['experiment_index'] in {'1','16'}]
    write_rows(folder/'smoke_two.csv',smoke,list(mapping[0]))
    if args.stage=='manifest':
        errors=[]; frames=[]; durations=[]
        for row in rows:
            try:
                n=int(row['frame_count']); fps=float(row['fps']); duration=float(row['duration_seconds'])
                selected=json.loads(row['sampled_frame_indices'])
                if n<1 or fps<=0 or not np.isfinite(fps): raise ValueError('invalid count/FPS')
                if selected!=sample_indices(n) or len(selected)!=min(n,30): raise ValueError('sampling mismatch')
                if abs(duration-n/fps)>max(.02,1/fps): raise ValueError('duration mismatch')
                frames.append(n); durations.append(duration)
            except Exception as exc: errors.append(dict(video_id=row['video_id'],error=str(exc)))
        report=dict(video_count=len(rows),unique_ids=len(by_id),unique_outputs=len({r['output_path'] for r in rows}),
                    metadata_valid=len(frames),metadata_errors=errors,total_frames=sum(frames),total_duration_seconds=sum(durations),
                    duration_distribution_seconds=distribution(durations),frame_count_distribution=distribution(frames),
                    resolution_distribution=dict(Counter(r['width']+'x'+r['height'] for r in rows)),
                    fps_distribution=dict(Counter(r['fps'] for r in rows)),
                    sample_count_distribution=dict(Counter(r['sample_count'] for r in rows)),
                    sampling_checks_passed=not errors,frozen30_count=len(ids),smoke_selection=smoke)
        atomic_json(folder/'manifest_validation.json',report)
        print(json.dumps(report,indent=2))
        if len(rows)!=5138 or len(by_id)!=len(rows) or report['unique_outputs']!=len(rows) or errors:
            raise SystemExit('Manifest validation gate failed; do not proceed')
    else:
        active=[r for r in rows if r['analysis_status']!='pending']
        verification=[]
        for row in active:
            if row['render_status']!='complete': continue
            stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
                '-show_entries','stream=codec_name,pix_fmt,width,height,nb_frames,avg_frame_rate,duration',
                '-of','json',row['output_path']],text=True))['streams'][0]
            meta=json.loads((Path(cfg['output_root'])/'metadata'/(row['video_id']+'.json')).read_text())
            mask=cv2.imread(meta['segments'][0]['mask_path'],0)
            _,_,stats,_=cv2.connectedComponentsWithStats((mask>0).astype('uint8'),8)
            relative=Path(row['output_path']).relative_to(Path(cfg['output_root'])/'videos')
            review=Path(cfg['review_root'])/'videos'/relative
            verification.append(dict(video_id=row['video_id'],stream=stream,crop=meta['crop'],
                component_areas=sorted(stats[1:,cv2.CC_STAT_AREA].tolist(),reverse=True),
                review_reference_exists=review.is_file(),
                review_is_hardlink=review.is_file() and review.stat().st_ino==Path(row['output_path']).stat().st_ino))
            cap=cv2.VideoCapture(row['output_path']); panels=[]
            try:
                for index in (0,int(row['frame_count'])//2,int(row['frame_count'])-1):
                    cap.set(cv2.CAP_PROP_POS_FRAMES,index); ok,image=cap.read()
                    if not ok: raise IOError('Cannot inspect encoded output')
                    panel=np.zeros((248,224,3),np.uint8); panel[:224]=image
                    cv2.putText(panel,f'Encoded frame {index}',(3,240),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1)
                    panels.append(panel)
            finally: cap.release()
            cv2.imwrite(str(folder/(row['video_id']+'_encoded.jpg')),np.hstack(panels))
        atomic_json(folder/'smoke_output_verification.json',verification)
        report=dict(total_discovered=len(rows),analysis_status=dict(Counter(r['analysis_status'] for r in rows)),
                    render_status=dict(Counter(r['render_status'] for r in rows)),audit_status=dict(Counter(r['audit_status'] for r in rows)),
                    geometry_counts=dict(Counter(r['selected_geometry'] for r in active)),
                    review_required=sum(r['review_required']=='True' for r in active),
                    fallback_count=sum(bool(r['fallback_source']) for r in active),
                    multiple_segments=sum(int(r['number_of_segments'] or 0)>1 for r in active),
                    analysis_seconds=sum(float(r['analysis_time_seconds'] or 0) for r in active),
                    render_seconds=sum(float(r['render_time_seconds'] or 0) for r in active),
                    disk_bytes=sum(p.stat().st_size for p in Path(cfg['output_root']).rglob('*') if p.is_file()),
                    results=[{k:r[k] for k in ['video_id','selected_geometry','geometry_score','second_best_geometry',
                        'geometry_score_margin','review_reason','fallback_source','number_of_segments',
                        'crop_size_original_pixels','analysis_status','render_status','audit_status','warning_message',
                        'analysis_time_seconds','render_time_seconds','output_path']} for r in active])
        atomic_json(folder/'runtime_results.json',report)
        write_rows(folder/'runtime_results.csv',active)
        print(json.dumps(report,indent=2))


if __name__=='__main__': main()
