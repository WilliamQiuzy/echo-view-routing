"""Deterministic complete-range sampling, independent of video I/O."""
import numpy as np


def repair_indices(frame_count, proposed):
    if frame_count < 1:
        raise ValueError('frame_count must be positive')
    target = min(frame_count, 30)
    if frame_count <= 30:
        return list(range(frame_count))
    required = {0, frame_count // 2, frame_count - 1}
    selected = required | {int(i) for i in proposed if 0 <= int(i) < frame_count}
    while len(selected) > target:
        # Remove the most redundant non-anchor; deterministic tie breaking.
        ordered = sorted(selected)
        remove = min((min(i - ordered[k-1], ordered[k+1] - i), i)
                     for k, i in enumerate(ordered) if i not in required)[1]
        selected.remove(remove)
    while len(selected) < target:
        ordered = sorted(selected)
        choices = [(b-a, (a+b)//2) for a, b in zip(ordered, ordered[1:]) if b-a > 1]
        selected.add(max(choices, key=lambda p: (p[0], -p[1]))[1])
    return sorted(selected)


def sample_indices(frame_count):
    if frame_count < 1:
        raise ValueError('frame_count must be positive')
    proposed = np.linspace(0, frame_count-1, min(frame_count, 30), dtype=int).tolist()
    # Replace the closest non-endpoint with the exact middle before repair.
    if frame_count > 30 and frame_count // 2 not in proposed:
        k = min(range(1, len(proposed)-1), key=lambda j: abs(proposed[j]-frame_count//2))
        proposed[k] = frame_count // 2
    return repair_indices(frame_count, proposed)
