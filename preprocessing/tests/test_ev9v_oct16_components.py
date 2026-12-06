"""Diagnostics must neither mutate masks nor silently discard small islands."""
import numpy as np
from echo_fov.ev9v_oct16.components import component_diagnostics


def test_detached_component_changes_bbox_without_mutating_mask():
    mask=np.zeros((100,100),bool); mask[20:80,20:60]=True; mask[40:50,80:90]=True
    before=mask.copy(); d,largest=component_diagnostics(mask)
    assert np.array_equal(mask,before)
    assert d['connected_component_count']==2
    assert d['largest_component_area']==2400
    assert d['second_largest_component_area']==d['detached_component_area']==100
    assert d['detached_component_fraction']==100/2500
    assert d['meaningful_detached_component'] and d['detached_component_affects_crop_bbox']
    assert largest.sum()==2400


def test_internal_island_does_not_expand_bbox():
    mask=np.zeros((100,100),bool); mask[10:90,10:90]=True; mask[30:70,30:70]=False
    mask[40:50,40:50]=True
    d,_=component_diagnostics(mask)
    assert d['detached_component_present'] and d['meaningful_detached_component']
    assert not d['detached_component_affects_crop_bbox']


def test_small_island_reported_but_not_meaningful():
    mask=np.zeros((100,100),bool); mask[20:80,20:80]=True; mask[0,0]=True
    d,_=component_diagnostics(mask)
    assert d['detached_component_area']==1 and d['detached_component_present']
    assert not d['meaningful_detached_component']
