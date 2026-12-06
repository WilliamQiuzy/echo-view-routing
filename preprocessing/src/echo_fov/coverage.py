"""Coverage against an explicitly supplied reference, never inferred ground truth."""
import numpy as np


def calculate_coverage(extracted_mask, reference_mask):
    """Return pixel recall and precision; caller must record reference provenance.

    These scores describe overlap with the supplied reference. They become true
    fan coverage only when that reference is a trustworthy full-fan annotation.
    An automatic candidate derived from the extracted mask is only a proxy.
    """
    extracted = np.asarray(extracted_mask)
    reference = np.asarray(reference_mask)
    if extracted.ndim != 2 or reference.ndim != 2 or extracted.shape != reference.shape:
        raise ValueError('Extraction and reference must be 2D masks at matching native dimensions.')
    if extracted.dtype != bool or reference.dtype != bool:
        raise ValueError('Explicit Boolean masks are required; decode 0/255 PNGs with > 0.')
    reference_pixels = int(reference.sum())
    if reference_pixels == 0:
        raise ValueError('Coverage is undefined for an empty reference.')
    extracted_pixels = int(extracted.sum())
    intersection = int((extracted & reference).sum())
    return {
        'extracted_pixels': extracted_pixels,
        'reference_pixels': reference_pixels,
        'intersection_pixels': intersection,
        'missing_reference_pixels': reference_pixels - intersection,
        'extra_extracted_pixels': extracted_pixels - intersection,
        'coverage_percent': 100.0 * intersection / reference_pixels,
        'precision_percent': 100.0 * intersection / extracted_pixels if extracted_pixels else None,
        # Integer comparison ensures exactly 80% does not pass a strict cutoff.
        'coverage_gt_80': 5 * intersection > 4 * reference_pixels,
    }
