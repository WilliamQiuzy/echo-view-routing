"""Synthetic images only: these tests never read or process EV9V videos."""
import cv2
import numpy as np
import pytest

from echo_fov.fan_boundaries import (build_evidence,estimate_boundaries,optional_fastsam_refinement,
                                    smooth_boundary,score_boundary_candidate)
from echo_fov.fastsam_geometry import overlap,make_prompts


def video(mask, moving=None, dark=None, count=9, ui=False):
    rng=np.random.default_rng(325)
    stationary=rng.integers(8,28,mask.shape,dtype=np.uint8)
    frames=[]
    for _ in range(count):
        gray=np.zeros(mask.shape,np.uint8)
        gray[mask]=stationary[mask]
        if moving is not None:
            gray[moving & mask]=rng.integers(35,160,int((moving & mask).sum()),dtype=np.uint8)
        if dark is not None:
            gray[dark & mask]=stationary[dark & mask]//3
        if ui:
            gray[10:110,152:154]=rng.integers(70,180)
            cv2.putText(gray,'HI',(1,30),cv2.FONT_HERSHEY_SIMPLEX,.3,150,1)
            cv2.ellipse(gray,(140,25),(9,12),0,0,360,150,1)
        frames.append(cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR))
    return frames


def curved_field():
    yy,xx=np.mgrid[:120,:160]
    distal=100-.007*(xx-80)**2+4*np.sin(xx/12)
    return (xx>=25)&(xx<=130)&(yy>=20)&(yy<=distal)


def test_curved_irregular_distal_boundary_not_flat_or_circular():
    mask=curved_field()
    result=estimate_boundaries(video(mask))
    assert overlap(mask,result['mask'])>.97
    bottom=result['smoothed']['bottom'][30:125]
    assert np.ptp(bottom)>12
    truth=np.array([np.flatnonzero(mask[:,x])[-1] for x in range(30,125)])
    assert np.quantile(abs(bottom-truth),.95)<2


def test_asymmetric_fan_has_independent_sides():
    mask=np.zeros((120,160),np.uint8)
    cv2.fillPoly(mask,[np.array([[55,12],[78,18],[135,70],[125,105],[25,100],[14,65]])],1)
    mask=mask.astype(bool)
    result=estimate_boundaries(video(mask))
    assert overlap(mask,result['mask'])>.96
    assert abs(result['smoothed']['left'][70]-np.flatnonzero(mask[70])[0])<2
    assert abs(result['smoothed']['right'][70]-np.flatnonzero(mask[70])[-1])<2


def test_dark_valid_stationary_field_and_black_internal_hole():
    mask=curved_field()
    dark=np.zeros_like(mask)
    dark[30:85,75:130]=True
    frames=video(mask,dark=dark)
    for frame in frames:
        frame[45:65,50:65]=0
    result=estimate_boundaries(frames)
    assert result['evidence']['dynamic'].max()==0
    assert result['mask'][35:80,80:125].all()
    assert result['mask'][45:65,50:65].all()
    assert not result['mask'][:10].any()


def test_right_side_wider_than_dynamic_support():
    mask=curved_field()
    yy,xx=np.mgrid[:120,:160]
    moving=mask & (xx<75)
    result=estimate_boundaries(video(mask,moving=moving,dark=xx>=75))
    assert result['evidence']['dynamic'][50,120]==0
    assert result['evidence']['static'][50,120]>0
    assert result['mask'][50,120]
    assert result['smoothed']['right'][50]>=128


def test_interface_scale_text_and_loop_outside_field():
    mask=curved_field()
    result=estimate_boundaries(video(mask,ui=True))
    assert not result['mask'][:,150:].any()
    assert not result['mask'][:35,134:150].any()
    assert not result['mask'][:35,:20].any()
    assert overlap(mask,result['mask'])>.96


def test_irregular_cropped_field_not_forced_into_sector():
    yy,xx=np.mgrid[:120,:160]
    bottom=90+6*np.sin(xx/10)
    mask=(xx<125)&(yy>=0)&(yy<=bottom)&(xx>=np.maximum(0,yy*.2-9))
    result=estimate_boundaries(video(mask))
    assert result['mask'][0,20:120].all()
    assert result['mask'][10:35,0].all()
    assert overlap(mask,result['mask'])>.97


def test_temporal_median_ignores_one_bad_frame():
    mask=curved_field()
    frames=video(mask)
    clean=estimate_boundaries(frames)
    frames[4][:]=100
    corrupted=estimate_boundaries(frames)
    for name in ['left','right','bottom']:
        assert np.allclose(clean['median'][name],corrupted['median'][name],equal_nan=True)
    assert overlap(clean['mask'],corrupted['mask'])>.99


def test_no_candidate_keeps_image_boundaries_not_template():
    result=estimate_boundaries(video(curved_field()))
    final,curves,info=optional_fastsam_refinement(result,[None]*9,{})
    assert np.array_equal(result['mask'],final)
    assert info['geometry_fallback'] is False and not info['fastsam_used']
    assert info['no_valid_fastsam_candidate']


def test_fastsam_anatomy_candidate_rejected_and_cannot_replace_field():
    result=estimate_boundaries(video(curved_field()))
    anatomy=np.zeros_like(result['mask'])
    anatomy[45:75,65:95]=True
    evidence=result['evidence']['combined']
    prompts=make_prompts(result['mask'],np.zeros((120,160,3),np.uint8))
    score=score_boundary_candidate(anatomy,evidence,result['mask'],prompts,None,{})
    assert not score['accepted'] and score['boundary_evidence_agreement']<.1
    final,_,_=optional_fastsam_refinement(result,[anatomy]*9,{})
    assert overlap(result['mask'],final)>.99


def test_missing_boundaries_fail_without_geometry_fallback():
    with pytest.raises(ValueError,match='No usable ultrasound-field evidence'):
        estimate_boundaries([np.zeros((120,160,3),np.uint8)]*5)


def test_smoother_does_not_extrapolate_missing_domain():
    values=np.r_[np.full(10,np.nan),np.arange(20.),np.full(10,np.nan)]
    smooth=smooth_boundary(values,'bottom',{})
    assert np.isnan(smooth[:10]).all() and np.isnan(smooth[-10:]).all()


def test_evidence_uses_median_absolute_differences_and_median_intensity():
    frames=[]
    for value in [10,12,14,40,42]:
        image=np.zeros((60,80,3),np.uint8)
        image[10:50,15:65]=value
        frames.append(image)
    evidence=build_evidence(frames)
    assert evidence['dynamic_raw'][30,40]==2
    assert evidence['median_intensity'][30,40]==14
    assert evidence['static'][30,40]>0
    assert evidence['combined'][0,0]==0
