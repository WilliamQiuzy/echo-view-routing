# Preprocessing experiments: the dynamic-pixel mask and the hybrid method

This folder holds the code of two ways to find the ultrasound field in an echocardiography recording and to remove what lies around it (text, scales, the ECG trace, logos). Helena Li wrote both for this project in September and October 2026, and ran both over all 5,138 EV9V recordings.

**The released model does not use them.** Its input is a plain centre crop (see the main [README](../README.md), "How it works"). The code is here so that the experiments on preprocessing can be run again and compared with that input. It is not part of the `echoview` package, of its wheel or of its images, and it has its own requirements.

## The two methods

| | Dynamic pixel | Hybrid |
|---|---|---|
| Idea | Tissue moves, the display around it does not | The dynamic-pixel mask is only a coarse support; a fitted shape fills it; FastSAM may move the boundary by a few pixels |
| Frames read | up to 64, evenly spaced | 30, equally spaced |
| Learned model | none | FastSAM-s, input size 512 |
| Output | a mask at source size; frames with everything outside set to black | one square crop per recording, rendered at 224 × 224 |
| Code | `src/echo_fov/dynamic_pixels.py` | `src/echo_fov/fastsam_geometry.py`, `src/echo_fov/ev9v_oct16/` |

**Dynamic pixel.** For each pixel, the largest grey level minus the smallest over the sampled frames. Pixels whose range is above 12 (on the 0 to 255 scale) are kept. The result is opened with a 3 × 3 and closed with a 5 × 5 elliptical kernel, reduced to its largest connected component, and its holes are filled. No shape is fitted and nothing is learned. A second step computes review flags (dark or low-motion regions that the mask may have missed); the flags never change the mask.

**Hybrid.** The same range map with the same threshold gives the support. Within each stretch of a recording that keeps one screen layout, a shape is fitted to the support with RANSAC: sector, truncated sector, trapezoid, rectangle or square. FastSAM-s is prompted with points inside the eroded support and points on the display around it, its candidate masks are scored against the support and the fitted shape (the detector's own confidence carries a weight of 0.005), and one candidate per frame is chosen along the recording. The final mask is the fitted shape; FastSAM can only move its boundary within a band of 3 pixels and cannot remove the interior. When no candidate is accepted, the fitted shape alone is used (`geometry_fallback`). One square crop is planned from the union of a recording's masks, with a margin of 5% per side, and the recording is rendered at 224 × 224 with FFmpeg (H.264, CRF 18). Every recording gets a quality-control sheet and a list of reasons when it needs a look.

Two earlier variants of the FastSAM line are kept because the comparison between them is one of the experiments: `geometry_boundary_v2` (the one the hybrid method packages) and `evidence_boundaries_v3` (`src/echo_fov/fan_boundaries.py`, boundaries taken from the evidence without a fitted shape).

## What the original runs gave

Counts from the manifests and summaries of the runs of October 2026, in [`docs/evidence.json`](docs/evidence.json). Neither run was compared with a field outlined by a reader; the flags are the methods' own heuristics.

| Run over all 5,138 EV9V recordings | Result |
|---|---|
| Dynamic pixel | a mask for every recording (910,579 frames); 4,305 recordings carry at least one review flag, 833 carry none |
| Hybrid, analysed and rendered | 5,131; the other 7 failed in the analysis |
| Hybrid, shape chosen | sector 4,488, trapezoid 393, truncated sector 118, rectangle 78, square 54 |
| Hybrid, fitted shape alone (`geometry_fallback`) | 1,204 of the 5,131 |
| Hybrid, marked for review | 1,591, the 7 failures among them |

## Set up

```bash
cd preprocessing
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # the versions of the original runs (Pillow apart), Python 3.12
pip install --no-deps -e ..              # the released package: one test compares the centre crop with its rule
python scripts/fetch_fastsam.py          # hybrid only: downloads FastSAM-s.pt and checks its SHA-256
pytest                                   # 124 tests on synthetic recordings; no dataset, no FastSAM, no GPU
```

The hybrid method also needs `ffmpeg` and `ffprobe` on the path. Without them one test is skipped, and without the released package another.

Data locations come from environment variables, with these defaults under the working directory (`src/echo_fov/paths.py`):

| Variable | Default | Content |
|---|---|---|
| `EV9V_ROOT` | `data/ev9v` | EV9V: the videos, `Images/<recording>/*.jpg` and `raw/` |
| `CAMUS_ROOT` | `data/camus/CAMUS_public` | CAMUS |
| `ECHONET_DYNAMIC_ROOT` | `data/echonet/dynamic/EchoNet-Dynamic` | EchoNet-Dynamic |
| `ECHO_FOV_ARTIFACTS` | `artifacts` | where the two pilot runners of the dynamic-pixel mask write |

The hybrid pipeline takes its locations from `configs/ev9v_oct16.yaml` (`input_root`, `output_root`, `review_root`), relative to this folder or absolute.

## Run

**One recording under every input, as one picture.** The quickest way to see the difference:

```bash
python scripts/compare_inputs.py path/to/recording.mp4 --out sheet.jpg                 # needs the checkpoint and ffmpeg
python scripts/compare_inputs.py path/to/recording.mp4 --out sheet.jpg --skip-hybrid   # needs neither
```

The picture has the first, the middle and the last frame in three rows, and in columns the source frame, the centre crop of the released model, the dynamic-pixel result and the hybrid method's rendered frame.

**Dynamic pixel over a folder of recordings** (each recording a folder of numbered JPEG frames, as in EV9V's `Images/`):

```bash
python scripts/run_dynamic_pixel_all.py --source "$EV9V_ROOT/Images" --output artifacts/dynamic-pixel --workers 4
python scripts/audit_preprocessing_results.py --help
```

**Hybrid over a folder of videos**, in four separate stages that can each be resumed:

```bash
python scripts/run_ev9v_oct16_pipeline.py manifest --config configs/ev9v_oct16.yaml   # inventory, frozen
python scripts/run_ev9v_oct16_pipeline.py analyze  --config configs/ev9v_oct16.yaml   # masks, shape, crop; no video is written
python scripts/run_ev9v_oct16_pipeline.py render   --config configs/ev9v_oct16.yaml   # the 224 x 224 recordings
python scripts/run_ev9v_oct16_pipeline.py audit    --config configs/ev9v_oct16.yaml   # reads every output back
```

`--video-id`, `--limit` and `--subset-manifest` restrict a stage; `--dry-run` only reads the configuration and the manifest. Met with a recording that a stage has already finished, `analyze` and `render` stop with an error unless they are told what to do: `--resume` skips the finished ones whose files still check, `--retry-failed` takes the failed and the interrupted ones, `--force` runs all of them again.

The output root then holds `videos/` (the rendered recordings), `masks/<id>/segment_NNN/` (the final mask and the evidence behind it, at source size), `metadata/<id>.json` (shape, crop, review reasons, checksums), `qc/<id>.jpg` (the quality-control sheet), `manifests/` and `logs/`. Recordings marked for review are linked a second time under the review root. A recording is named by the first 20 hexadecimal digits of the SHA-256 of its path below the input root. A layout change is placed halfway between the two sampled frames around it, so a change shorter than the gap between samples can be missed.

## The experiments

| Script | What it does |
|---|---|
| `scripts/run_dynamic_pixel_pilot.py` | the first pilot of the dynamic-pixel mask on ten EV9V recordings; needs a manifest of your own (its form is at the top of the script) |
| `scripts/run_dynamic_pixel_45_case_pilot.py` | the mask on 15 recordings each of EV9V, CAMUS and EchoNet-Dynamic, drawn with a fixed seed |
| `scripts/run_dynamic_pixel_all.py` | the full run |
| `scripts/calculate_fan_coverage.py`, `scripts/audit_preprocessing_results.py` | coverage of a reference region by the mask, and a check of a finished run |
| `scripts/run_fastsam_fan.py` | the FastSAM pilot on 20 recordings, with either variant (`configs/fastsam_fan.yaml`) |
| `scripts/prepare_ev9v_full.py`, `run_fastsam_full.py`, `compare_ev9v_full.py`, `finish_ev9v_full.py` (with `ev9v_full_common.py`) | v2 against v3 over all of EV9V |
| `scripts/run_ev9v_oct16_pipeline.py` | the hybrid method as it was run for the processed dataset |
| `scripts/report_ev9v_oct16_*.py`, `scripts/finalize_ev9v_oct16_cohort30_review.py` | reports of the validation on 30 recordings and of the full analysis and render |
| `scripts/compare_inputs.py` | one recording under every input (added for this repository) |

The other runners take `--output`, `--experiment` or `--run-root`, with defaults under `artifacts/` in the working directory, so run them from this folder. Some of them expect the outputs of an earlier script there, under the folder names of the original runs: `prepare_ev9v_full.py`, for one, checks the three pilot folders first.

**What is not here.** No recording, mask, picture or rendered video. No list of recording names. Not the three scripts that built the pilot's review reports: those reports folded in notes from a look at sampled pictures that was not a reader's, and cannot be made again from the code. No training: the comparisons in which a view model was trained on these inputs were made with the project's research code, which is not in this repository.

## How this copy was checked

On 2026-12-06 the code of this folder was run on the project's server and compared with the stored outputs of the original runs, on 30 EV9V training recordings for each method ([`docs/evidence.json`](docs/evidence.json), `parity_2026_12_06`).

| Method | Compared | Equal |
|---|---|---|
| Dynamic pixel | final mask of 30 recordings | 30 of 30, pixel for pixel |
| Hybrid | crop of 30 recordings | 30 of 30 |
| Hybrid | final mask of their 35 layout segments | 35 of 35, pixel for pixel |
| Hybrid | review flag, review reasons and fallback of 30 recordings | 30 of 30 each |

The 21 source files whose checksums the hybrid run recorded in its configuration snapshot are byte for byte the files of this folder. `scripts/compare_inputs.py` was run with the real pipeline on two of those recordings and gave the stored crop for both.

[`docs/PROVENANCE.md`](docs/PROVENANCE.md) lists every file, where it comes from and whether it was changed. Of its 72 files, 55 are the author's byte for byte. 8 were changed: five for the locations of data, the package's `__init__.py` (the original imported modules that are not in this folder), one test file that read datasets on one machine and now builds small recordings itself, and this README. 9 were added here.

## Licence

The code of this folder is under the repository's MIT licence, with its author's agreement. FastSAM is used through the `ultralytics` package, which is under AGPL-3.0, and the FastSAM-s checkpoint is Ultralytics' file: neither is part of this repository, and `scripts/fetch_fastsam.py` downloads the checkpoint from its publisher. If you distribute something built on the hybrid method, read that licence.
