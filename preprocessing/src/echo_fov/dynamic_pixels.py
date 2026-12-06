"""Native-coordinate temporal FOV masks; no fitted geometry or learned inputs."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PIXEL_CHANGE_THRESHOLD = 12


def sample_even_frames(frame_count, max_frames=64):
    if frame_count < 1 or max_frames < 1:
        raise ValueError('Frame count and max_frames must be positive.')
    return np.rint(np.linspace(0, frame_count - 1, min(frame_count, max_frames))).astype(int).tolist()


def compute_temporal_motion(frames, max_frames=64, *, intensity_scale=None):
    frames = np.asarray(frames)
    if frames.ndim != 3 or not all(frames.shape):
        raise ValueError('Expected nonempty (T, H, W) grayscale frames.')
    if frames.dtype != np.uint8 and intensity_scale != '0-255':
        raise ValueError('Threshold 12 requires uint8 or explicitly verified intensity_scale="0-255".')
    if not np.isfinite(frames).all() or frames.min() < 0 or frames.max() > 255:
        raise ValueError('Verified 0-255 frames must be finite and within [0,255].')
    indices = sample_even_frames(len(frames), max_frames)
    sampled = frames[indices].astype(np.float32, copy=True)
    return sampled.max(axis=0) - sampled.min(axis=0), indices


def fill_holes(mask):
    # Padding ensures the flood seed is background even when foreground touches (0,0).
    padded = np.pad(np.asarray(mask, dtype=np.uint8), 1)
    flood = padded.copy()
    cv2.floodFill(flood, None, (0, 0), 2)
    return (padded.astype(bool) | (flood == 0))[1:-1, 1:-1]


def clean_mask(raw, opening_kernel=(3, 3), closing_kernel=(5, 5), iterations=1):
    for kernel in (opening_kernel, closing_kernel):
        if len(kernel) != 2 or any(v < 1 or v % 2 != 1 for v in kernel):
            raise ValueError('Morphology kernels must have positive odd dimensions.')
    if iterations < 1:
        raise ValueError('Morphology iterations must be positive.')
    clean = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, opening_kernel), iterations=iterations)
    return cv2.morphologyEx(clean, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, closing_kernel), iterations=iterations).astype(bool)


def largest_component(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, dtype=bool)
    return labels == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def build_dynamic_mask(frames, *, intensity_scale=None, opening_kernel=(3, 3), closing_kernel=(5, 5), iterations=1):
    motion, indices = compute_temporal_motion(frames, intensity_scale=intensity_scale)
    raw = motion > PIXEL_CHANGE_THRESHOLD
    cleaned = clean_mask(raw, opening_kernel, closing_kernel, iterations)
    largest = largest_component(cleaned)
    final = fill_holes(largest)
    summary = dict(frame_count=len(frames), height=frames.shape[1], width=frames.shape[2],
                   dtype=str(frames.dtype), sampled_frame_indices=indices, threshold=PIXEL_CHANGE_THRESHOLD,
                   intensity_scale='0-255', morphology=dict(opening_kernel=opening_kernel,
                   closing_kernel=closing_kernel, iterations=iterations, shape='ellipse'),
                   raw_foreground_pixel_count=int(raw.sum()), post_morphology_foreground_count=int(cleaned.sum()),
                   largest_component_pixel_count=int(largest.sum()), final_mask_pixel_count=int(final.sum()),
                   final_mask_area_fraction=float(final.mean()), status='success' if final.any() else 'failure',
                   failure_reason=None if final.any() else 'No foreground remains after thresholding/morphology.')
    stages = dict(temporal_motion_map=motion, threshold_mask=raw, cleaned_mask=cleaned,
                  largest_component_mask=largest, final_mask=final)
    return (final if final.any() else None), summary, stages


def apply_mask(frames, mask):
    if mask is None or mask.dtype != bool or frames.shape[1:3] != mask.shape:
        raise ValueError('A successful Boolean mask matching native frame dimensions is required.')
    result = frames.copy()
    result[:, ~mask] = 0
    return result


def export_mask_png(mask, output_path=None):
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError('Expected a 2D mask.')
    png = mask.astype(np.uint8) * 255
    if output_path is not None:
        Image.fromarray(png).save(Path(output_path))
    return png


def assess_quality(frames, motion, mask):
    """Heuristic review evidence, never a reference FOV or input to extraction.

    Connected intensity support can include overlays and cannot reveal entirely
    black peripheral tissue. Closing only probes local missing pockets, not an
    assumed sector shape. All cutoffs are global and recorded by the runner.
    """
    peak = frames.max(axis=0)
    support = clean_mask(peak > 5)
    n, labels, _, _ = cv2.connectedComponentsWithStats(support.astype(np.uint8), connectivity=8)
    touching = np.unique(labels[mask])
    touching = touching[touching != 0]
    support = np.isin(labels, touching) if len(touching) else np.zeros_like(mask)
    support = fill_holes(support | mask)
    probe = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    candidate = support | probe | mask
    missing = candidate & ~mask
    low = missing & (motion <= 12)
    dark = low & (peak <= 12)
    static = low & (peak > 12)
    active = missing & (motion > 12)
    denom = max(1, int(candidate.sum()))
    metrics = {name + '_fraction': float(region.sum() / denom) for name, region in
               [('suspected_missing', missing), ('missing_low_motion', low), ('missing_dark', dark),
                ('missing_static_visible', static), ('missing_active', active)]}
    metrics['candidate_area_pixels'] = denom
    metrics['largest_missing_region_fraction'] = float(largest_component(missing).sum() / denom)
    metrics['retained_low_motion_fraction'] = float((mask & (motion <= 12)).sum() / max(1, mask.sum()))
    metrics['retained_dark_fraction'] = float((mask & (peak <= 12)).sum() / max(1, mask.sum()))
    reasons = []
    if metrics['missing_low_motion_fraction'] >= .10:
        reasons.append('large_low_motion_omission')
    if metrics['missing_dark_fraction'] >= .05:
        reasons.append('large_dark_omission')
    if metrics['suspected_missing_fraction'] >= .15:
        reasons.append('large_total_omission')
    if metrics['largest_missing_region_fraction'] >= .05:
        reasons.append('large_contiguous_omission')
    if mask.mean() < .10:
        reasons.append('small_extracted_area')
    metrics['review_status'] = 'suspected_bad_extraction' if reasons else 'no_large_omission_flag'
    metrics['review_reasons'] = ';'.join(reasons)
    return metrics, dict(qa_candidate_region=candidate, qa_missing_low_motion=low,
                         qa_missing_dark=dark, qa_missing_active=active)
