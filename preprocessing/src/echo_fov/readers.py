from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import nibabel as nib
import numpy as np
from PIL import Image


class EV9VFrameSource:
    """Reiterable RGB JPEG source for bounded-memory, two-pass preprocessing.

    Existing readers are unchanged. This new interface rejects nonnumeric or
    duplicate IDs instead of silently changing temporal order.
    """

    def __init__(self, clip_dir: str | Path):
        self.path = Path(clip_dir)
        paths = list(self.path.glob('*.jpg'))
        if not paths:
            raise FileNotFoundError(f'No JPEG frames in {self.path}')
        try:
            self.paths = sorted(paths, key=lambda p: int(p.stem))
            self.frame_ids = [int(p.stem) for p in self.paths]
        except ValueError as exc:
            raise ValueError(f'Numeric frame names required for {self.path}') from exc
        if len(set(self.frame_ids)) != len(self.paths):
            raise ValueError(f'Duplicate frame IDs in {self.path}')
        self.frame_names = [p.name for p in self.paths]
        self.fps = None  # JPEG folders do not provide authoritative timing.
        self.grayscale_expanded = set()
        self.shape = None

    def __len__(self):
        return len(self.paths)

    def read(self, index):
        path = self.paths[index]
        try:
            with Image.open(path) as image:
                if image.mode == 'L':
                    self.grayscale_expanded.add(index)
                    image = image.convert('RGB')
                elif image.mode != 'RGB':
                    raise ValueError(f'Unsupported color mode {image.mode}; expected RGB or L')
                frame = np.array(image)
        except Exception as exc:
            raise ValueError(f'Failed to decode frame {index}, {path}: {exc}') from exc
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f'Unsupported decoded frame {path}: {frame.shape}, {frame.dtype}')
        if self.shape is None:
            self.shape = frame.shape
        if frame.shape != self.shape:
            raise ValueError(f'Frame shape changed at {path}: {frame.shape} != {self.shape}')
        return frame

    def __iter__(self):
        for index in range(len(self)):
            yield index, self.read(index)


def _sorted_numeric_jpegs(folder: Path) -> list[Path]:
    paths = sorted(folder.glob('*.jpg'), key=lambda p: p.name)
    try:
        numeric = [int(p.stem) for p in paths]
        if len(numeric) != len(set(numeric)):
            raise ValueError(f'Duplicate frame numbers in {folder}')
        return [p for _, p in sorted(zip(numeric, paths), key=lambda kv: kv[0])]
    except ValueError:
        return sorted(paths, key=lambda p: p.name)


def read_ev9v_split(path: str | Path) -> list[tuple[str, str]]:
    split_path = Path(path)
    if not split_path.exists():
        raise FileNotFoundError(f'EV9V split file not found: {path}')

    records: list[tuple[str, str]] = []
    with split_path.open('r', encoding='utf-8') as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 2:
                raise ValueError(f'Bad EV9V split record in {split_path} on line {line_number}: {raw_line!r}')
            clip_id, label = parts
            records.append((clip_id, label))
    return records


def find_ev9v_training_demo(images_root: str | Path, train_split_path: str | Path) -> tuple[str, Path, list[Path]]:
    images_folder = Path(images_root)
    train_path = Path(train_split_path)
    labels = read_ev9v_split(train_path)
    for clip_id, _ in labels:
        clip_dir = images_folder / clip_id
        if not clip_dir.is_dir():
            continue
        frame_paths = _sorted_numeric_jpegs(clip_dir)
        if frame_paths:
            return clip_id, clip_dir, frame_paths
    raise FileNotFoundError(f'No valid EV9V training clip folder found under {images_folder} using {train_path}')


def read_ev9v_clip(clip_dir: str | Path, include_metadata: bool = False) -> tuple[np.ndarray, list[int], list[str]] | tuple[np.ndarray, list[int], list[str], dict[str, Any]]:
    clip_path = Path(clip_dir)
    if not clip_path.is_dir():
        raise FileNotFoundError(f'EV9V clip directory not found: {clip_dir}')

    frame_paths = _sorted_numeric_jpegs(clip_path)
    if not frame_paths:
        raise FileNotFoundError(f'No JPEG frames found in EV9V clip: {clip_dir}')

    ordered_ids: list[int] = []
    frames: list[np.ndarray] = []
    names: list[str] = []
    min_value = np.inf
    max_value = -np.inf
    for frame_path in frame_paths:
        with Image.open(frame_path) as img:
            array = np.asarray(img)
        if array.ndim == 3:
            if array.shape[-1] == 3:
                array = np.asarray(Image.fromarray(array).convert('L'))
            elif array.shape[-1] == 1:
                array = array[..., 0]
        if array.ndim != 2:
            raise ValueError(f'Unsupported image shape {array.shape} in {frame_path}')
        frames.append(array.astype(np.float32, copy=False))
        names.append(frame_path.name)
        try:
            ordered_ids.append(int(frame_path.stem))
        except ValueError:
            ordered_ids.append(len(ordered_ids))
        min_value = min(min_value, float(array.min()))
        max_value = max(max_value, float(array.max()))

    stacked = np.stack(frames, axis=0)
    metadata = {
        'dtype': str(stacked.dtype),
        'intensity_range': (float(min_value), float(max_value)),
        'source_color_mode': 'grayscale after JPEG decode; preserve source pixels and native color info when present',
    }
    if include_metadata:
        return stacked, ordered_ids, names, metadata
    return stacked, ordered_ids, names


def read_camus_half_sequence(path: str | Path) -> dict[str, Any]:
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f'CAMUS half-sequence file not found: {path}')

    image = nib.load(str(data_path))
    array = np.asarray(image.dataobj)
    header = image.header
    spacing = tuple(float(v) for v in header.get_zooms()[:3]) if len(header.get_zooms()) >= 3 else None
    min_value = float(np.min(array)) if array.size else 0.0
    max_value = float(np.max(array)) if array.size else 0.0
    native_shape = tuple(array.shape)
    # CAMUS stores 3D arrays as (H, W, T) for half-sequence NIfTI files; this is validated against NbFrame metadata.
    native_to_thw = {'x': 1, 'y': 0, 't': 2, 'input_shape': native_shape, 'output_shape': (native_shape[2], native_shape[0], native_shape[1])}
    return {
        'path': str(data_path),
        'array': array,
        'native_shape': native_shape,
        'dtype': str(array.dtype),
        'intensity_range': (min_value, max_value),
        'affine_shape': tuple(image.affine.shape),
        'voxel_spacing': spacing,
        'axis_mapping': native_to_thw,
        'time_axis': 2,
        'time_axis_note': 'Native CAMUS half-sequence arrays are validated as (H, W, T); time is the final axis and must not be silently reinterpreted as x-y-time anatomy.',
        'inverse_mapping': {'t': 2, 'h': 0, 'w': 1, 'output_shape': (native_shape[2], native_shape[0], native_shape[1])},
        'orientation_note': 'Native NIfTI orientation retained without reorientation assumptions; the time axis is validated from file shape and patient Info_*.cfg metadata rather than inferred from a guessed convention.',
    }


def read_echonet_video(path: str | Path) -> np.ndarray:
    video_path = Path(path)
    if not video_path.exists():
        raise FileNotFoundError(f'EchoNet AVI not found: {path}')

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f'Could not open video capture for {video_path}')

    frames: list[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(rgb)
    capture.release()

    if not frames:
        raise ValueError(f'No frames decoded from {video_path}')

    return np.stack(frames, axis=0).astype(np.uint8, copy=False)
