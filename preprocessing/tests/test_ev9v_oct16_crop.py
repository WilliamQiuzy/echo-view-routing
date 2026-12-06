"""Synthetic coordinate assertions; no source videos."""
import numpy as np
from echo_fov.ev9v_oct16.crop import plan_crop, transform_frame, validate_crop


def test_union_offcenter_square_and_padding():
    a=np.zeros((240,320),bool); a[10:110,0:70]=True
    b=np.zeros_like(a); b[80:200,30:100]=True
    plan=plan_crop([a,b])
    assert plan['mask_bbox']==[0,10,100,200]
    assert plan['crop_center_x']==50 and plan['crop_center_y']==105
    assert plan['crop_right']-plan['crop_left']==plan['crop_bottom']-plan['crop_top']
    assert plan['pad_left']>0
    validate_crop(plan,a.shape)


def test_color_exact_size_fixed_crop_no_distortion():
    mask=np.zeros((240,320),bool); mask[40:200,80:240]=True
    frame=np.zeros((240,320,3),np.uint8); frame[80:160,120:200]=(20,100,240)
    plan=plan_crop([mask]); saved=dict(plan)
    for scale in [1,.5]:
        out=transform_frame((frame*scale).astype('uint8'),mask,plan)
        assert out.shape==(224,224,3)
        assert out[...,2].max()>out[...,1].max()>out[...,0].max()
        y,x=np.nonzero(out[...,2]>10)
        assert abs((x.max()-x.min())-(y.max()-y.min()))<=1
    assert plan==saved


def test_zero_padding_remains_black():
    mask=np.zeros((240,320),bool); mask[:,0:20]=True
    plan=plan_crop([mask]); out=transform_frame(np.full((240,320,3),255,np.uint8),mask,plan)
    assert not out[:,0].any()
    assert out[:,100:124].any()
