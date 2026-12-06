"""Synthetic geometries and explicit review/fallback semantics; not executed."""
from pathlib import Path
import numpy as np
import pytest
from echo_fov.ev9v_oct16.config import load_config
from echo_fov.ev9v_oct16.geometry import choose_geometry, classify, review_reasons
from echo_fov.ev9v_oct16.masking import dynamic_envelope, final_mask


def config():
    return load_config(Path(__file__).resolve().parents[1]/'configs/ev9v_oct16.yaml')


def synthetic(kind):
    y,x=np.mgrid[:120,:160]
    mask=(y>=12)&(abs(x-80)<=y-12)&((x-80)**2+(y-12)**2<=100**2)
    if kind=='truncated_sector': mask &= y>=40
    if kind=='trapezoid': mask=(y>=30)&(y<105)&(x>=60-.4*y)&(x<=100+.4*y)
    if kind=='rectangle': mask=(y>=20)&(y<110)&(x>=25)&(x<135)
    if kind=='square': mask=(y>=20)&(y<100)&(x>=35)&(x<115)
    return mask


@pytest.mark.parametrize('kind',['sector','truncated_sector','trapezoid','rectangle','square'])
def test_geometry_classification(kind):
    mask=synthetic(kind)
    ev=dict(support=mask,dynamic=mask.astype(float),peak=mask.astype('uint8')*100,ui=np.zeros_like(mask))
    fitted,info=choose_geometry(ev,[mask]*3,config())
    assert info['selected_geometry']==kind
    assert (fitted&mask).sum()/mask.sum()>.94
    assert set(info['family_scores'])=={'sector','truncated_sector','trapezoid','rectangle'}


def test_ambiguous_and_geometry_fallback():
    info=dict(selected_geometry='sector',score=.9,geometry_score_margin=.001)
    reasons=review_reasons(info,'geometry_fallback',True,config())
    assert {'AMBIGUOUS_GEOMETRY','GEOMETRY_FALLBACK','NO_RELIABLE_FASTSAM_MASK'}<=set(reasons)
    mask=synthetic('sector')
    final,_,diag=final_mask(mask,[None]*3,dict(dynamic=mask.astype(float),ui=np.zeros_like(mask)),config())
    assert diag['geometry_only_fallback']
    assert np.array_equal(final,mask)


def test_dynamic_envelope_never_full_frame():
    mask=synthetic('trapezoid')
    result=dynamic_envelope(mask,np.zeros_like(mask))
    assert result.any() and not result.all()
    with pytest.raises(ValueError): dynamic_envelope(np.zeros_like(mask),np.zeros_like(mask))


def test_protected_dark_interior():
    mask=synthetic('sector'); evidence=mask.astype(float); evidence[45:80,65:95]=0
    final,_,_=final_mask(mask,[evidence>0]*5,dict(dynamic=evidence,ui=np.zeros_like(mask)),config())
    assert final[50:75,70:90].all()
