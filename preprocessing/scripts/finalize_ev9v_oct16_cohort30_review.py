"""Join explicitly recorded visual assessments to the frozen-cohort diagnostics."""
import csv
import json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'ev9v_processed_oct16/logs/validation30'


def main():
    rows=list(csv.DictReader((FOLDER/'per_video.csv').open()))
    labels=json.loads((FOLDER/'visual_assessments.json').read_text())
    if len(rows)!=30 or set(labels)!={r['experiment_index'] for r in rows}:
        raise ValueError('Exactly one manually recorded assessment is required for each frozen video')
    categories={'ACCEPT_REGULAR','ACCEPT_NONREGULAR','REVIEW_GEOMETRY','REVIEW_CROP','REVIEW_UI_LEAKAGE','REVIEW_DETACHED_COMPONENT','FAIL'}
    for row in rows:
        assessment=labels[row['experiment_index']]
        if assessment['category'] not in categories: raise ValueError('Unknown review label')
        row.update(visual_category=assessment['category'],visual_concerns=';'.join(assessment['concerns']),visual_notes=assessment['notes'])
        row['combined_review_required']=row['review_required']=='True' or assessment['category'].startswith('REVIEW') or assessment['category']=='FAIL'
        row['all_review_reasons']=';'.join(filter(None,[row['review_reason'],assessment['category'] if assessment['category'].startswith('REVIEW') or assessment['category']=='FAIL' else '']))
    with (FOLDER/'per_video_reviewed.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader();writer.writerows(rows)
    summary=json.loads((FOLDER/'technical_summary.json').read_text())
    segments=[]
    for row in rows:
        meta=json.loads((ROOT/'ev9v_processed_oct16/metadata'/(row['video_id']+'.json')).read_text())
        for segment in meta['segments']:
            for stage in ('final','geometry'):
                d=segment[stage+'_components']
                segments.append(dict(experiment_index=row['experiment_index'],video_id=row['video_id'],
                    segment_id=segment['segment_id'],start_frame=segment['start_frame'],
                    end_frame_exclusive=segment['end_frame_exclusive'],mask_stage=stage,
                    geometry_family=segment['geometry']['selected_geometry'],
                    **{k:v for k,v in d.items() if k not in {'component_areas','mask_bbox','largest_component_bbox'}},
                    mask_bbox=json.dumps(d['mask_bbox']),largest_component_bbox=json.dumps(d['largest_component_bbox'])))
    with (FOLDER/'per_segment_components.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(segments[0]));writer.writeheader();writer.writerows(segments)
    summary['all_segment_geometry_counts']=dict(Counter(s['geometry_family'] for s in segments if s['mask_stage']=='final'))
    summary['multiple_segment_video_count']=sum(int(r['number_of_segments'])>1 for r in rows)
    summary['all_segments_regular_fan_video_count']=sum(r['regular_fan']=='True' for r in rows)
    counts=Counter(a['category'] for a in labels.values())
    summary.update(visual_category_counts={k:counts[k] for k in sorted(categories)},
        visually_acceptable_regular_count=counts['ACCEPT_REGULAR'],visually_acceptable_nonregular_count=counts['ACCEPT_NONREGULAR'],
        visual_review_required_count=sum(a['category'].startswith('REVIEW') or a['category']=='FAIL' for a in labels.values()),
        combined_review_required_count=sum(r['combined_review_required'] for r in rows),
        geometry_review_count=sum('geometry' in a['concerns'] for a in labels.values()),
        crop_review_count=sum('crop' in a['concerns'] for a in labels.values()),
        ui_leakage_review_count=sum('ui' in a['concerns'] for a in labels.values()),
        detached_component_visual_review_count=sum('detached' in a['concerns'] for a in labels.values()),
        visually_flagged_but_not_automatically_flagged=[r['experiment_index'] for r in rows if r['review_required']!='True' and r['visual_category'].startswith('REVIEW')])
    (FOLDER/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    table=['| Video | View | Geometry | Components | Detached fraction | Auto review | Visual label | Notes |',
           '|---|---|---|---:|---:|---|---|---|']
    for row in rows:
        table.append('| '+ ' | '.join([f"[{row['experiment_index']}](qc/{Path(row['qc_path']).name})",row['view'],row['selected_geometry'],row['connected_component_count'],
            f"{float(row['detached_component_fraction']):.4%}",row['review_required'],row['visual_category'],row['visual_notes']])+' |')
    (FOLDER/'visual_review_table.md').write_text('\n'.join(table)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
