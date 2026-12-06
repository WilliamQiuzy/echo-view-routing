# Where each file of this folder comes from

The author's working folder was copied on 2026-12-06 (text files only). It was under no version control. An earlier state of the hybrid pipeline is commit `53a2246` of 2026-10-17 in the author's own repository, which is not public. The working files are the ones the processed dataset was made with: the 21 source checksums that the run recorded in its configuration snapshot are theirs.

Of the 72 files, 55 are byte for byte the author's, 8 were changed and 9 were added. The last column is the start of the SHA-256 of the author's file. Where a default location changed, a run records a location relative to the working directory where the original recorded a path of one machine.

| File | State | Original |
|---|---|---|
| `README.md` | changed: replaced: the original was a list of links to outputs that are not here. | `2064d35dcbfb522a` |
| `configs/ev9v_oct16.yaml` | changed: `input_root` no longer names a machine (the run's `config_sha256` therefore differs from the original run's). | `087a37c61692a28d` |
| `configs/fastsam_fan.yaml` | unchanged. | `b702f56f968b289e` |
| `docs/PROVENANCE.md` | added in this repository: this file |  |
| `docs/evidence.json` | added in this repository |  |
| `pytest.ini` | unchanged. | `4d5193eb36807e46` |
| `requirements-test.txt` | added in this repository: what the folder's tests need |  |
| `requirements.txt` | added in this repository: the versions of the original environment, Pillow apart |  |
| `scripts/audit_preprocessing_results.py` | unchanged. | `499822a160f161b8` |
| `scripts/calculate_fan_coverage.py` | unchanged. | `fa2bf061514139d7` |
| `scripts/compare_ev9v_full.py` | unchanged. | `4d7c2339f3f983ea` |
| `scripts/compare_inputs.py` | added in this repository: one recording under every input |  |
| `scripts/ev9v_full_common.py` | unchanged. | `66f148ca26d11c7c` |
| `scripts/fetch_fastsam.py` | added in this repository: the checked download of the checkpoint |  |
| `scripts/finalize_ev9v_oct16_cohort30_review.py` | unchanged. | `a036e0fb46cfca0f` |
| `scripts/finish_ev9v_full.py` | unchanged. | `0b17971ecdc521d8` |
| `scripts/prepare_ev9v_full.py` | changed: default of `--input` from `echo_fov.paths`. | `2320f49266a29138` |
| `scripts/report_ev9v_oct16_cohort30.py` | unchanged. | `1dc06dea5cb63540` |
| `scripts/report_ev9v_oct16_full_analysis.py` | unchanged. | `d589a5b82ddc59fa` |
| `scripts/report_ev9v_oct16_full_render.py` | unchanged. | `1ef6e77288e8a168` |
| `scripts/report_ev9v_oct16_validation.py` | unchanged. | `a4ce934c0f5ff767` |
| `scripts/run_dynamic_pixel_45_case_pilot.py` | changed: data locations from `echo_fov.paths`; the project root is the folder above the script where the original named a machine's folder. | `1be43762acabba8e` |
| `scripts/run_dynamic_pixel_all.py` | changed: default of `--source` from `echo_fov.paths`. | `feb8cbd19aa06489` |
| `scripts/run_dynamic_pixel_pilot.py` | changed: data locations from `echo_fov.paths`; the manifest is looked for as `manifests/dev_manifest.json` under the artifacts folder (the original name carried a date), with a clear message when it is absent. | `ab310c13f6d46afb` |
| `scripts/run_ev9v_oct16_pipeline.py` | unchanged. The same file is in the author's commit `53a2246`. | `d539c8cfd991667f` |
| `scripts/run_fastsam_fan.py` | unchanged. | `392ad34d716a2952` |
| `scripts/run_fastsam_full.py` | unchanged. | `4e390cf906e5cf59` |
| `src/echo_fov/__init__.py` | changed: replaced by one line; the original imported modules that are not in this folder. | `9a1dab35e4178694` |
| `src/echo_fov/coverage.py` | unchanged. | `8e8a3386ea9f5dce` |
| `src/echo_fov/dynamic_pixels.py` | unchanged. The same file is in the author's commit `53a2246`. | `2a2c0e8a77e1878c` |
| `src/echo_fov/ev9v_oct16/__init__.py` | unchanged. The same file is in the author's commit `53a2246`. | `99a6478c6fedc531` |
| `src/echo_fov/ev9v_oct16/analysis.py` | unchanged. The author's commit `53a2246` holds an earlier state of it. | `8d31da4a3a44ba3c` |
| `src/echo_fov/ev9v_oct16/audit.py` | unchanged. The same file is in the author's commit `53a2246`. | `f13c79db0a7f6b94` |
| `src/echo_fov/ev9v_oct16/candidates.py` | unchanged. The same file is in the author's commit `53a2246`. | `dff49b9faa20b9d9` |
| `src/echo_fov/ev9v_oct16/components.py` | unchanged. | `9d96263db3e5436b` |
| `src/echo_fov/ev9v_oct16/config.py` | unchanged. The same file is in the author's commit `53a2246`. | `59799fea6760e4c7` |
| `src/echo_fov/ev9v_oct16/crop.py` | unchanged. The same file is in the author's commit `53a2246`. | `0c5f86e7b688277e` |
| `src/echo_fov/ev9v_oct16/dynamic.py` | unchanged. The same file is in the author's commit `53a2246`. | `042e948aac4b60de` |
| `src/echo_fov/ev9v_oct16/geometry.py` | unchanged. The same file is in the author's commit `53a2246`. | `26be33130fd7f86b` |
| `src/echo_fov/ev9v_oct16/manifest.py` | unchanged. The same file is in the author's commit `53a2246`. | `8a7c312b16155140` |
| `src/echo_fov/ev9v_oct16/masking.py` | unchanged. The same file is in the author's commit `53a2246`. | `d016e2a8af4911b8` |
| `src/echo_fov/ev9v_oct16/models.py` | unchanged. The same file is in the author's commit `53a2246`. | `78f71deb14e9d872` |
| `src/echo_fov/ev9v_oct16/pipeline.py` | unchanged. The author's commit `53a2246` holds an earlier state of it. | `3c1e19ba7e2f925a` |
| `src/echo_fov/ev9v_oct16/prompts.py` | unchanged. The same file is in the author's commit `53a2246`. | `ce88be76a49f993d` |
| `src/echo_fov/ev9v_oct16/render.py` | unchanged. The same file is in the author's commit `53a2246`. | `df549bb180078e07` |
| `src/echo_fov/ev9v_oct16/review.py` | unchanged. The author's commit `53a2246` holds an earlier state of it. | `c0fe97cbe6da0f89` |
| `src/echo_fov/ev9v_oct16/sampling.py` | unchanged. The same file is in the author's commit `53a2246`. | `8eb157ffa1f1faf7` |
| `src/echo_fov/ev9v_oct16/subset.py` | unchanged. | `e6fa6bc0577a1d8e` |
| `src/echo_fov/ev9v_oct16/temporal.py` | unchanged. The same file is in the author's commit `53a2246`. | `038c421084b5d697` |
| `src/echo_fov/fan_boundaries.py` | unchanged. | `1305823a9c5da48a` |
| `src/echo_fov/fastsam_geometry.py` | unchanged. The same file is in the author's commit `53a2246`. | `18141141cfcde8b5` |
| `src/echo_fov/paths.py` | added in this repository: data locations from environment variables |  |
| `src/echo_fov/readers.py` | unchanged. | `227dcbd7c53081ea` |
| `tests/test_compare_inputs.py` | added in this repository |  |
| `tests/test_coverage.py` | unchanged. | `7a6e99e0f2cce9ad` |
| `tests/test_dynamic_pixel_pilot.py` | unchanged. | `6f6030a53aa7efcc` |
| `tests/test_dynamic_pixels.py` | unchanged. | `a55dfe40df15d4fb` |
| `tests/test_ev9v_full.py` | unchanged. | `dca385073e6b5480` |
| `tests/test_ev9v_full_comparison.py` | unchanged. | `d04d4384db5984d4` |
| `tests/test_ev9v_oct16_audit.py` | unchanged. | `d191e6b9f2dd494d` |
| `tests/test_ev9v_oct16_components.py` | unchanged. | `fcaf559dd97de029` |
| `tests/test_ev9v_oct16_crop.py` | unchanged. | `20e8babb9990bd28` |
| `tests/test_ev9v_oct16_geometry.py` | unchanged. | `f03f73513d096b2a` |
| `tests/test_ev9v_oct16_render.py` | unchanged. | `e39c26ead8b9661c` |
| `tests/test_ev9v_oct16_resume.py` | unchanged. | `7fba4f1c93c7c847` |
| `tests/test_ev9v_oct16_review.py` | unchanged. | `b5efb8be1e1964d3` |
| `tests/test_ev9v_oct16_sampling.py` | unchanged. | `b7a363d7893412aa` |
| `tests/test_fan_boundaries.py` | unchanged. | `b8cba03419b3e1e8` |
| `tests/test_fastsam_fan.py` | unchanged. | `4b15ad6e5d1f0625` |
| `tests/test_fastsam_geometry.py` | unchanged. | `7b17be5911720193` |
| `tests/test_fetch_fastsam.py` | added in this repository |  |
| `tests/test_readers.py` | changed: rewritten: builds small recordings itself where the original read datasets on one machine. | `b22a76838dbf7bfc` |

Left out of the author's folder: the other lines of work (shape fitting without FastSAM, fan refinement, temporal localisation, the 224 crop mode, quality screening); the builders of reports and hand-overs, among them the three scripts of the FastSAM pilot's review reports; the author's notes on the hybrid pipeline, which were written before it was first run; the notebooks; every output and every list of recordings.
