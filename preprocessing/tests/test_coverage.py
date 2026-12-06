import numpy as np
import pytest
from echo_fov.coverage import calculate_coverage


def test_exact_eighty_does_not_pass_strict_cutoff():
    reference = np.ones((1, 5), dtype=bool)
    extracted = np.array([[1, 1, 1, 1, 0]], dtype=bool)
    result = calculate_coverage(extracted, reference)
    assert result['coverage_percent'] == 80
    assert result['coverage_gt_80'] is False
    assert result['missing_reference_pixels'] == 1


def test_full_image_cannot_game_precision():
    reference = np.zeros((10, 10), dtype=bool)
    reference[3:7, 3:7] = True
    result = calculate_coverage(np.ones_like(reference), reference)
    assert result['coverage_percent'] == 100
    assert result['precision_percent'] == 16
    assert result['coverage_gt_80'] is True


def test_empty_extraction_and_invalid_reference():
    reference = np.ones((3, 3), dtype=bool)
    result = calculate_coverage(np.zeros_like(reference), reference)
    assert result['coverage_percent'] == 0
    assert result['precision_percent'] is None
    with pytest.raises(ValueError, match='empty reference'):
        calculate_coverage(reference, np.zeros_like(reference))


def test_native_shape_and_boolean_validation():
    with pytest.raises(ValueError, match='native dimensions'):
        calculate_coverage(np.ones((3, 3), bool), np.ones((4, 4), bool))
    with pytest.raises(ValueError, match='Boolean'):
        calculate_coverage(np.ones((3, 3), np.uint8), np.ones((3, 3), bool))
