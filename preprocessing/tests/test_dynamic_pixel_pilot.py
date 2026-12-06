from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image


SCRIPT_PATH = Path(__file__).resolve().parents[1] / 'scripts' / 'run_dynamic_pixel_pilot.py'


spec = importlib.util.spec_from_file_location('dynamic_pixel_pilot', SCRIPT_PATH)
module = importlib.util.module_from_spec(spec)
assert spec is not None and spec.loader is not None
spec.loader.exec_module(module)


def test_exported_mask_png_is_binary_0_255_and_round_trips(tmp_path):
    original = np.array([
        [False, True, False],
        [True, True, True],
        [False, True, False],
    ], dtype=bool)
    png_path = tmp_path / 'mask.png'

    png = module.export_mask_png(original, png_path)
    assert png.dtype == np.uint8
    assert set(np.unique(png).tolist()) <= {0, 255}

    reloaded = np.array(Image.open(png_path))
    assert reloaded.dtype == np.uint8
    assert set(np.unique(reloaded).tolist()) <= {0, 255}
    assert np.array_equal(reloaded > 0, original)


def test_dynamic_pixel_baseline_keeps_internal_boolean_mask():
    frames = np.array([
        [[0, 0, 0], [0, 0, 0]],
        [[0, 255, 255], [0, 255, 255]],
        [[0, 255, 255], [0, 255, 255]],
        [[0, 255, 255], [0, 255, 255]],
    ], dtype=np.uint8)

    mask, _, _, _ = module._apply_dynamic_pixel_baseline(frames)
    assert mask.dtype == bool
    assert mask.shape == (2, 3)
    assert mask.sum() >= 1
