"""Synthetic-only tests. Created for later execution by explicit authorization."""
import pytest
from echo_fov.ev9v_oct16.sampling import sample_indices, repair_indices


@pytest.mark.parametrize('n',[1,10,29,30,31,60,300])
def test_count_unique_sorted_anchors_deterministic(n):
    indices=sample_indices(n)
    assert len(indices)==min(n,30)
    assert indices==sorted(set(indices))==sample_indices(n)
    assert {0,n//2,n-1}<=set(indices)
    if n<=30: assert indices==list(range(n))
    else:
        gaps=[b-a for a,b in zip(indices,indices[1:])]
        assert max(gaps)<=2*(n-1)/29+1


def test_duplicate_repair_maximizes_spacing():
    indices=repair_indices(300,[0,0,0,150,150,299,299])
    assert len(indices)==30
    assert len(set(indices))==30
    assert {0,150,299}<=set(indices)
    assert indices==repair_indices(300,[0,0,0,150,150,299,299])
    assert max(b-a for a,b in zip(indices,indices[1:]))<=19


def test_invalid_count():
    with pytest.raises(ValueError): sample_indices(0)
