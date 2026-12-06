#!/usr/bin/env python3
"""One recording under the inputs that the project tried, side by side in one picture.

  python scripts/compare_inputs.py <video file> --out sheet.jpg [--skip-hybrid] [--work DIR] [--config configs/ev9v_oct16.yaml]

Rows: the first, the middle and the last frame. Columns:
  source          the frame as it is in the file
  centre crop     the released model's input: short side to 256, central 224 x 224, reduced to grey levels
  dynamic pixel   the frame with everything outside the dynamic-pixel mask set to black (source size)
  hybrid          the frame of the hybrid method's rendered recording (geometry + FastSAM, square crop, 224 x 224)

The hybrid column runs the staged pipeline of ``echo_fov.ev9v_oct16`` on this one recording in a working folder
(manifest, analyze, render), so it needs ffmpeg, PyTorch, Ultralytics and the checked FastSAM-s checkpoint
(``scripts/fetch_fastsam.py``). ``--skip-hybrid`` leaves the column out and needs none of them.
"""
import argparse
import csv
import os
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from echo_fov.dynamic_pixels import apply_mask, build_dynamic_mask  # noqa: E402

SIDE, SHORT = 224, 256
PANEL = 320
VIDEO_SUFFIXES = {'.mp4', '.avi', '.mov', '.mkv'}


def read_video(path: Path) -> list:
    """Every frame of a video file, RGB uint8, in file order."""
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, image = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    capture.release()
    if not frames:
        raise ValueError(f'no frame could be read from {path}')
    return frames


def centre_crop(frame: np.ndarray) -> np.ndarray:
    """The released model's input for one RGB frame (the rule of ``echoview.frames.crop_uint8``)."""
    image = Image.fromarray(frame).convert('RGB')
    width, height = image.size
    scale = SHORT / min(width, height)
    image = image.resize((max(SIDE, round(width * scale)), max(SIDE, round(height * scale))), Image.BILINEAR)
    width, height = image.size
    left, top = (width - SIDE) // 2, (height - SIDE) // 2
    return np.asarray(image.crop((left, top, left + SIDE, top + SIDE)), dtype=np.uint8)


def to_grey(frame: np.ndarray) -> np.ndarray:
    """The mean of the three channels in each of them (the rule of ``echoview.frames.to_grey``)."""
    grey = (frame.astype(np.uint16).sum(-1) // 3).astype(np.uint8)
    return np.repeat(grey[..., None], 3, axis=-1)


def dynamic_pixel(frames: list) -> tuple:
    """(masked RGB frames or None when the method finds no field, the method's own summary)."""
    grey = np.stack([cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in frames])
    mask, summary, _stages = build_dynamic_mask(grey, intensity_scale='0-255')
    if mask is None:
        return None, summary
    return apply_mask(np.stack(frames), mask), summary


def hybrid(video: Path, config: Path, work: Path) -> tuple:
    """The frames of the hybrid method's rendered recording and its manifest row. Runs the three stages in ``work``."""
    import yaml

    from echo_fov.ev9v_oct16.pipeline import main as pipeline

    work, video = Path(work).resolve(), Path(video).resolve()      # the pipeline reads relative locations from its own folder
    settings = yaml.safe_load(Path(config).read_text())
    checkpoint = Path(settings['checkpoint'])
    checkpoint = checkpoint if checkpoint.is_absolute() else (Path(config).resolve().parent.parent / checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f'no FastSAM-s checkpoint at {checkpoint}: run scripts/fetch_fastsam.py first')
    source = work / 'input' / 'recordings'
    source.mkdir(parents=True)
    shutil.copy2(video, source / video.name)
    settings.update(input_root=str(work / 'input'), output_root=str(work / 'processed'), review_root=str(work / 'nonregular'),
                    checkpoint=str(checkpoint), expected_video_count=1)
    # The pipeline's loader takes the folder above the configuration as the code's root, so the configuration of this
    # one run has to lie beside the real one. It is removed when the stages have ended.
    own = Path(config).resolve().parent / f'.one_recording_{os.getpid()}.yaml'
    own.write_text(yaml.safe_dump(settings, sort_keys=False))
    try:
        for stage in ('manifest', 'analyze', 'render'):
            code = pipeline([stage, '--config', str(own)])
            if code:
                raise RuntimeError(f"stage {stage} of the hybrid pipeline ended with {code}; see {work / 'processed' / 'logs' / (stage + '.log')}")
    finally:
        own.unlink(missing_ok=True)
    with (work / 'processed' / 'manifests' / 'ev9v_oct16_manifest.csv').open(newline='') as stream:
        row = next(csv.DictReader(stream))
    if row['render_status'] != 'complete':
        raise RuntimeError(f"the hybrid pipeline did not render the recording: {row['warning_message'] or row['analysis_status']}")
    return read_video(Path(row['output_path'])), row


def panel(image, title: str) -> np.ndarray:
    """One letterboxed tile with its title underneath; a missing image gives a black tile."""
    canvas = np.zeros((PANEL + 28, PANEL, 3), np.uint8)
    if image is not None:
        height, width = image.shape[:2]
        scale = min(PANEL / width, PANEL / height)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        x, y = (PANEL - size[0]) // 2, (PANEL - size[1]) // 2
        canvas[y:y + size[1], x:x + size[0]] = small
    cv2.putText(canvas, title[:44], (4, PANEL + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def positions(count: int) -> list:
    return [0, (count - 1) // 2, count - 1]


def sheet(frames: list, masked, rendered) -> np.ndarray:
    """The picture: three rows of frames, one column per input. ``rendered`` is None when the hybrid column is left out."""
    rows = []
    places = positions(len(frames))
    for row, index in enumerate(places):
        tiles = [panel(frames[index], f'source, frame {index}'),
                 panel(to_grey(centre_crop(frames[index])), 'centre crop, grey (released input)'),
                 panel(None if masked is None else masked[index], 'dynamic pixel' if masked is not None else 'dynamic pixel: no field found')]
        if rendered is not None:
            at = positions(len(rendered))[row]
            tiles.append(panel(rendered[at], f'hybrid, frame {at}'))
        rows.append(np.hstack(tiles))
    return np.vstack(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('video', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs' / 'ev9v_oct16.yaml')
    parser.add_argument('--work', type=Path, help='folder for the hybrid pipeline\'s files (kept); default: a temporary folder, removed afterwards')
    parser.add_argument('--skip-hybrid', action='store_true')
    args = parser.parse_args(argv)
    if not args.video.is_file() or args.video.suffix.lower() not in VIDEO_SUFFIXES:
        print(f'error: {args.video} is not a video file ({", ".join(sorted(VIDEO_SUFFIXES))})', file=sys.stderr)
        return 2
    try:
        frames = read_video(args.video)
        masked, summary = dynamic_pixel(frames)
        rendered, row = None, None
        if not args.skip_hybrid:
            if args.work:
                if args.work.exists() and any(args.work.iterdir()):
                    raise ValueError(f'{args.work} is not empty')
                args.work.mkdir(parents=True, exist_ok=True)
                rendered, row = hybrid(args.video, args.config, args.work)
            else:
                with tempfile.TemporaryDirectory() as folder:
                    rendered, row = hybrid(args.video, args.config, Path(folder))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(sheet(frames, masked, rendered)).save(args.out, quality=92)
    except ImportError as error:
        print(f'error: the hybrid column needs a package that is not installed ({error}); '
              'install requirements.txt or use --skip-hybrid', file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f'error: {type(error).__name__}: {error}', file=sys.stderr)
        return 1
    print(f'{len(frames)} frames; dynamic pixel keeps {100 * summary["final_mask_area_fraction"]:.1f}% of the frame ({summary["status"]})')
    if row is not None:
        print(f'hybrid: geometry {row["selected_geometry"] or "-"}, review required {row["review_required"]}'
              + (f' ({row["review_reason"]})' if row.get('review_reason') else ''))
    print(f'wrote {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
