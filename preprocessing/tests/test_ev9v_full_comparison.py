from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from compare_ev9v_full import compare_masks, aligned_intervals, distribution, select_review, summarize


def entry(i,view='A4C'):
    return dict(video_id=str(i),view=view,v2_processing_status='completed',v3_processing_status='completed',
        final_mask_iou=.9,disagreement_fraction=.1,mask_area_difference=-.05,
        v2_dynamic_coverage=.98,v3_dynamic_coverage=.96,v2_interface_leakage=0,v3_interface_leakage=0,
        fallback_disagreement=False,segment_count_difference=0)


def test_disagreement_is_xor_over_union_in_original_coordinates():
    a=np.zeros((6,8),bool); a[:,1:5]=True
    b=np.zeros_like(a); b[:,3:7]=True
    r=compare_masks(a,b)
    assert r['final_mask_iou']==pytest.approx(1/3)
    assert r['disagreement_fraction']==pytest.approx(2/3)
    assert r['v2_pixels_not_in_v3']==r['v3_pixels_not_in_v2']==12
    assert r['mask_area_difference']==0
    with pytest.raises(ValueError,match='align'):
        compare_masks(a,b[:3])


def test_compare_every_overlap_interval_when_segment_counts_differ():
    a=[dict(start_frame=0,end_frame_exclusive=10),dict(start_frame=10,end_frame_exclusive=30)]
    b=[dict(start_frame=0,end_frame_exclusive=7),dict(start_frame=7,end_frame_exclusive=18),dict(start_frame=18,end_frame_exclusive=30)]
    assert aligned_intervals(a,b,30)==[(0,7),(7,10),(10,18),(18,30)]


def test_review_is_reproducible_unique_balanced_and_includes_failures():
    rows=[entry(i, ['A4C','PLHLA','SC4C'][i%3]) for i in range(180)]
    rows[1].update(v2_processing_status='failed_with_reason')
    rows[2].update(v3_processing_status='failed_with_reason')
    rows[3].update(fallback_disagreement=True)
    rows[4].update(segment_count_difference=2)
    for r in rows[1:3]: r.pop('final_mask_iou')
    a=select_review(rows,100,325)
    assert a==select_review(rows,100,325)
    assert len(a)==len({r['video_id'] for r in a})==100
    assert {r['view'] for r in a}=={'A4C','PLHLA','SC4C'}
    assert {'1','2','3','4'} <= {r['video_id'] for r in a}
    assert all(r['human_review_category']=='' for r in a)


def test_percentiles_and_iqr_are_reported():
    d=distribution([0,1,2,3,4])
    assert d['median']==2 and d['iqr']==2
    assert d['p05']==pytest.approx(.2) and d['p95']==pytest.approx(3.8)
    assert distribution([])['n']==0


def test_complete_comparison_qc_and_report_on_synthetic_video(tmp_path,monkeypatch):
    import json
    import ev9v_full_common as full
    from test_ev9v_full import make_video,cfg
    from compare_ev9v_full import compare_video,qc_sheet,figures,report
    row=make_video(tmp_path)
    configs={}; statuses={}
    monkeypatch.setattr(full,'predict_candidates',lambda *a,**k:([],set()))
    for method in ['v2','v3']:
        config=cfg(method); configs[method]=config
        out=full.video_dir(tmp_path/method,row)
        full.process_video(row,out,method,config,None,'cpu')
        full.mark_complete(row,out,config)
        statuses[method]={row['video_id']:dict(row,processing_status='completed')}
        full.atomic_json(tmp_path/method/'run_complete.json',dict(total_processing_seconds=1.,session_wall_seconds=2.))
    (tmp_path/'comparison').mkdir()
    full.atomic_json(tmp_path/'configs/preserved_pilot_checksums.json',{})
    item=compare_video(row,statuses,tmp_path,configs)
    assert 0<=item['disagreement_fraction']<=1
    stats=summarize([item]); review=select_review([item])
    qc_sheet(item,row,tmp_path,tmp_path/'comparison/qc/test.png')
    figures([item],tmp_path/'comparison/figures')
    summary=report(tmp_path,[item],stats,review,1.)
    assert summary['paired_valid']==1 and summary['manual_review_count']==1
    assert summary['view_disagreement_rank'][0]['n']==1
    assert (tmp_path/'comparison/qc/test.png').is_file()
    assert len(list((tmp_path/'comparison/figures').glob('*.png')))==9
    assert '| Metric | V2 mean |' in (tmp_path/'comparison/v2_vs_v3_summary.md').read_text()
