import cv2
import numpy as np
import pytest

from echo_fov.fastsam_geometry import (fit_fan_geometry, make_prompts, score_candidate,
    boundary_consensus, temporal_path, erode, dilate, overlap, dynamic_prior,static_interface_mask)


def sector():
    yy,xx=np.mgrid[:120,:160]
    return (yy>=12)&(abs(xx-80)<=yy-12)&((xx-80)**2+(yy-12)**2<=100**2)


def config():
    return dict(min_area=.08,max_area=.85,candidate_threshold=.48,boundary_band_px=3)


def score(mask,g):
    frame=np.zeros((*g.shape,3),np.uint8)
    return score_candidate(mask,g.astype(float),g,make_prompts(g,frame),g,config())


@pytest.mark.parametrize('kind',['sector','truncated_sector','trapezoid','rectangle'])
def test_actual_geometry_families(kind):
    g=sector()
    yy,xx=np.mgrid[:120,:160]
    if kind=='truncated_sector':
        g &= yy>=40
    elif kind=='rectangle':
        g=(yy>=20)&(yy<110)&(xx>=25)&(xx<135)
    elif kind=='trapezoid':
        g=(yy>=30)&(yy<105)&(xx>=60-.4*yy)&(xx<=100+.4*yy)
    fit,diag=fit_fan_geometry(g)
    assert diag['family']==kind
    assert overlap(g,fit)>.94


def test_depth_scale_candidate_rejected_and_removed():
    g=sector()
    bad=g.copy()
    bad[15:110,153:157]=True
    bad[80,125:157]=True
    result=score(bad,g)
    assert not result['accepted']
    assert result['far_outside_fraction']>0
    _,final,_,_=boundary_consensus(g,[bad]*5,g.astype(float),config())
    assert not final[15:110,153:157].any()
    assert not (final & ~dilate(g,3)).any()


def test_upper_right_ui_loop():
    g=sector()
    bad=g.astype('uint8')
    cv2.ellipse(bad,(135,30),(15,20),0,0,360,1,3)
    cv2.line(bad,(110,50),(135,50),1,2)
    result=score(bad.astype(bool),g)
    assert not result['accepted']
    assert result['thin_appendage_penalty']>0
    _,final,_,_=boundary_consensus(g,[bad.astype(bool)]*5,g.astype(float),config())
    assert not final[10:40,130:145].any()


def test_dark_stationary_interior_preserved():
    g=sector()
    evidence=g.astype(float)
    evidence[45:90,60:100]=0
    anatomy=evidence>0
    _,final,_,_=boundary_consensus(g,[anatomy]*5,evidence,config())
    assert final[50:85,65:95].all()
    assert np.all(final[erode(g,3)])


def test_anatomy_following_mask_cannot_delete_fan():
    g=sector()
    anatomy=np.zeros_like(g)
    anatomy[60:100,65:100]=True
    assert not score(anatomy,g)['accepted']
    _,final,_,_=boundary_consensus(g,[anatomy]*5,g.astype(float),config())
    assert overlap(final,g)>.98


def test_one_bad_frame_among_good_frames():
    g=sector()
    bad=np.zeros_like(g)
    bad[60:100,65:100]=True
    a={'score':.85}
    b={'score':.95}
    path=temporal_path([[(a,g)],[(a,g)],[(a,g),(b,bad)],[(a,g)],[(a,g)]],g)
    assert np.array_equal(path[2][1],g)
    _,final,_,_=boundary_consensus(g,[g,g,bad,g,g],g.astype(float),config())
    assert np.array_equal(final,g)


def test_no_valid_candidate_uses_geometry_with_flag():
    g=sector()
    assert temporal_path([[],[],[]],g)==[None,None,None]
    _,final,_,info=boundary_consensus(g,[None]*3,g.astype(float),config())
    assert np.array_equal(final,g)
    assert info['geometry_only_fallback']


def test_dynamic_method_retained_but_not_final_mask():
    g=sector()
    rng=np.random.default_rng(325)
    frames=[]
    for _ in range(5):
        gray=np.zeros(g.shape,np.uint8)
        gray[g]=rng.integers(20,220,int(g.sum()),dtype=np.uint8)
        gray[45:90,60:100]=0
        frames.append(cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR))
    dynamic,support,coarse,summary=dynamic_prior(frames)
    assert summary['threshold']==12
    fitted,diag=fit_fan_geometry(support)
    assert fitted[55:85,70:95].all()


def test_no_dynamic_support_is_documented_failure():
    with pytest.raises(ValueError,match='No dynamic support'):
        dynamic_prior([np.zeros((120,160,3),np.uint8)]*5)


def test_static_depth_line_removed_even_when_geometry_is_too_wide():
    g=np.zeros((120,160),bool)
    g[20:115,20:159]=True
    frames=[]
    rng=np.random.default_rng(325)
    for _ in range(5):
        gray=np.zeros(g.shape,np.uint8)
        gray[30:100,40:130]=rng.integers(15,200,(70,90),dtype=np.uint8)
        gray[15:115,153]=rng.integers(70,200)
        frames.append(cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR))
    ui=static_interface_mask(frames)
    assert ui[20:110,153].all()
    assert not ui[30:100,40:130].any()
    geom=g & ~ui
    _,final,_,_=boundary_consensus(geom,[g]*5,g.astype(float),config(),ui)
    assert not (final & ui).any()
    assert final[40:90,50:120].all()
