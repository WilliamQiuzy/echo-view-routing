# Changelog

Notable changes to this project. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `preprocessing/`: the code of the project's two experiments on finding the ultrasound field in a recording, by Helena Li: the dynamic-pixel mask and the hybrid method (a fitted shape whose boundary FastSAM may move by a few pixels), with their runners, tests and configuration. The released model does not use them; its input is still the centre crop. The folder is outside the package, the wheel and the images, and has its own requirements. `preprocessing/README.md` says how to run them, `preprocessing/docs/evidence.json` holds the counts of the original runs over EV9V and of a check of this copy against their stored outputs (30 recordings per method, every mask and crop equal), and `preprocessing/docs/PROVENANCE.md` lists where each file comes from.
- `preprocessing/scripts/compare_inputs.py`: one recording under the centre crop, the dynamic-pixel mask and the hybrid method, as one picture.
- `preprocessing/scripts/fetch_fastsam.py`: downloads the FastSAM-s checkpoint from its publisher and puts it in place only when its SHA-256 is the recorded one. Ultralytics' code and checkpoint are AGPL-3.0 and are not part of this repository.

## [1.3.2] - 2026-12-01

The model, its weights and its decoder are unchanged. This version adds one read of the test benchmark for `echoview classify`, studies on development data in four parts with the code and the training options they needed (`docs/ABLATIONS.md`), and a folder with what the project's report needs (`docs/report/`). Fifteen cells of the comparison tables were a tie of the last digit that had been rounded down, and are corrected: 786 of 800 is 98.3%, where 98.2% stood. No other number of release 1.3.1 changes.

### Added

- `docs/EVALUATION.md`, "One read of the test benchmark for `classify`": the plan of one read that scores what `echoview classify` returns on the single recordings of the test benchmark, written before any of its numbers. `python -m echoview.evaluation.classify_read trial` holds the code to the development report without reading the test benchmark, and `read` makes the read. The code and the plan were reviewed before the plan was committed.
- `echoview.pipeline.classification`: the rule of `classify` as a function of a recording's window logits. `Ensemble.classify` calls it and returns what it returned before.
- `docs/evaluation/classify_test.json` and `docs/evaluation/classify_trial.json`: the outputs of that read and of its trial on development data. They hold pooled numbers and the edges of bins, and they name no recording.

- `docs/ABLATIONS.md`: the plan of studies on development data that a review of the documents asked for, written before any of its numbers. Part 1 needs no model: every subset of the three seeds, five simpler decoders and the released decoder without its view test, the decoder at every setting of its grid, and one temperature for the probabilities (`python -m echoview.evaluation.ablations`). Part 2 runs the published models and the stage-2 models on the selection half under 26 changes of the images and of the timing, and on recordings of a view the system does not know (`python -m echoview.evaluation.stress`). Neither reads the test benchmark.
- `Ensemble.window_logits(..., shown=...)`: for those studies, the frames that every window shows can be given in place of the plan's own.

- `docs/ABLATIONS.md`, section 12, and `python -m echoview.evaluation.arms`: the plan and the code of part 4, in which stage 3 is to be trained again in three ways from the published stage-2 models: the published recipe once more, the recipe without its input changes (`--strength 0`), and the recipe with a mirror (`--mirror 0.5`). The plan asks what the input changes add under the five conditions where part 2 found the published system far from the stage-2 ensemble, and whether a model that has seen mirrored frames stands a mirrored image. It was written with the results of parts 1 to 3 known, and it says what that weakens. It was committed before any model of part 4 was trained, and none of its models is published.
- `echoview-train --mirror P` (stage-3 loop): every group of windows is mirrored left to right with a probability of P. The draw comes from a stream of its own. Without the option the model is fed what it was fed before and a run keeps the identity it had: the published recipes do not mirror. The `config.json` of a run gains a line that says so.
- `echoview-train`: the `done.json` of a finished run says in how many sessions its updates were made (`sessions`: 1, and one more for every checkpoint the run went on from).
- `docs/ablations/stored.json` and `docs/ABLATIONS.md`, section 9: the results of part 1 on the selection half. On the multi streams the three seeds together have the highest segment F1 (0.959), and the best single seed is 0.001 below them. On pair streams, and for single recordings by the majority rule, they are not the highest. For segment F1 on the multi streams the released decoder is ahead of no decoder, of a mode filter, of a mean filter and of a minimum duration, and a Viterbi path with one number is not shown to differ from the released decoder (0.953 against 0.959). By the majority rule no decoder, the two filters and the minimum duration read one single recording more right than the released decoder (282 against 281 of 284). The decoder depends on its threshold: 7 of its 40 settings, the published one among them, lie within 0.02 of the published one. One temperature of 0.30 lowers the log loss of the single recordings and is a candidate, not a change.
- `docs/ABLATIONS.md`, section 10, and `python -m echoview.evaluation.open_points`: the plan and the code of part 3, written after part 1 was read and before any number of part 3. It takes what the file of part 1 does not show: the decoder at thresholds above its grid and what the rule chooses then, the rule on the selection half with every setting it weighs, how many peaks the decoder's view test drops, every other decoder at every value of its number, and temperatures below 0.30 with the streams scored under the fitted temperature. It reads the stored development logits and no test file. The plan and the code were reviewed before they were committed. `ablations.one_temperature` now takes the values to try; without them it tries those of part 1, as before.
- `docs/ablations/forward.json` and `docs/ABLATIONS.md`, section 9: the results of part 2. A mirrored image is the largest loss on the multi streams: segment F1 falls from 0.959 to 0.730, and the stage-2 ensemble loses 0.214 under it. When every window shows one frame sixteen times the loss is 0.136, and none of the 24 other conditions costs more than 0.047; shuffled frames cost 0.026. On the unchanged frames the stage-2 ensemble has 0.962 where the published system has 0.959, a difference that is not shown. Under five conditions the published system's value is much the higher: by 0.313 under noise with a spread of 25 grey levels, by 0.254 under a blur of 2 pixels and by 0.179 at 64 pixels. Nearly every recording of EV9V's ninth view is named PSAX, most with a probability above 0.9, and the probability tells little about that view.
- `docs/ablations/open.json` and `docs/ABLATIONS.md`, section 11: the results of part 3. With thresholds above its grid the rule keeps the published decoder setting, and no added setting is above it on either half. The decoder's view test drops 19 of 503 peaks on the selection half and changes no sample there. Two of the Viterbi path's 8 costs, the chosen one and the next, lie within 0.02 of the chosen one. The fit of the temperature takes 0.05, the lowest value tried again, and at that temperature the multi streams lose 0.053.
- `tools/write_ablation_results.py`: writes the results of parts 2 and 3 from their output files, and asks the file first for many of the sentences that say something without a number. A test holds the document to what it prints. The two texts were checked against the files twice by an independent reader before they were committed. The checks found no wrong number and a number of sentences that said more than the files carry, which were rewritten. Two ties of the last digit in the tables of part 2 were found later and corrected on 2026-11-28 (see "Changed").
- `docs/ablations/arms.json` and `docs/ABLATIONS.md`, section 13: the results of part 4. Nine models were trained, none is published, and the test benchmark was not read. On the unchanged frames the recipe trained again has 0.957 where the published system has 0.959, a difference that is not shown. Under noise with a spread of 25 grey levels and under a blur of 2 pixels the input changes are most of what stage 3 adds, with shares of 0.918 and 0.825. At 64 pixels and at a contrast of 0.5 the share is not told apart from one half, and for speckle two trainings of the recipe give two sentences, so that neither stands. The arm with a mirror is "not supported on development data". Under the mirrored image it has 0.903 where the recipe trained again has 0.737. On the unchanged frames it is 0.014 lower, and the interval of that difference lies below zero there and under eleven other conditions. Of the plan's four expectations two held, the one about the input changes held for three of its five conditions, and the one about the mirror did not.
- `tools/write_arms_results.py`: writes the results of part 4 from its output file and from that of part 2, and asks the files first for the sentences that say something without a number. Two of them need the package: that every model is the run the plan names, option for option, and that no weight file is a published one. Some sentences cannot be asked of a file: when the run happened and what the server did, which are from the logs of the run, and what the report checked before it wrote its file, which is in its code. A test holds the document to what the tool prints, and holds the plan to the text that was committed before the run. Before the commit an independent reader checked the text against the files twice, and another the tool and its tests twice. No number contradicted the files except two ties of the last digit that had been rounded down: one accuracy of a training run (15,352 of 16,000 windows, now 0.960) and one end of an interval of the cut recall (now -0.003). Sentences that said more than the files carry, or less than a reader needs, were rewritten, among them these: the text now says that the published system and the stage-2 ensemble were not run again and that their files are those of part 2, a headline names the one number it holds for, and the sentence of the README and of the model card names the verdict. Many sentences that the tool had not asked of the file were given a check or reworded.
- `docs/report/`: what the project's report needs about the final model, in one place. `FINAL_MODEL.md` names the final model, where its code and weights are, its headline results, why it was kept and the limits a report has to state. `TRAINING_LOG.md` and `training_log.csv` hold the loss and the training accuracy of the three training stages for the three seeds. `MIMIC_MODEL_COMPARISON.md` and `mimic_model_comparison.csv` hold the agreement of the project's models with another classifier's view table on MIMIC-IV-Echo, and that table as a whole set against the published system. They are pooled numbers from the project's research code and name no recording. `README.md` is the folder's index.

### Read once (2026-11-26)

- The frozen EV9V test benchmark for what `echoview classify` returns on its 800 single recordings, by the plan of `docs/EVALUATION.md`: `classify`'s rule is not shown to differ from the majority rule. The largest mean probability reads 786 recordings right, where the majority of the decoded samples, the rule of the published numbers, reads 785. Two recordings are read right only by the first rule and one only by the second. The system is less sure than it is right: the mean probability is 0.958, and the calibration error is 0.025. The 14 wrong recordings have a median probability of 0.65 and the right ones 0.98, and the three seeds agree on every wrong one. `classify`, `segment` and every published number are unchanged by this read.

### Changed

- `docs/ABLATIONS.md`, section 9, part 1: the text was corrected after an independent check of it against `docs/ablations/stored.json`. No number was wrong. A headline about the lower thresholds, the sentence on the floors, the exchanged choice, the words on the ensemble, two rates of the Viterbi path and the reading of the row without the view test said more than the numbers carry, and they were rewritten. The numbers that the plan had promised and that stood only in the file were added: the other numbers of every decoder, every difference of the decoders and of the subsets of the seeds with its interval, and the three numbers of the rule for all 40 settings on both halves. The document also said of part 2 "Not run yet" when it had been started 12 minutes before. The section lists what changed.
- README and model card, "Limits": mirrored images and windows that show one frame are named as limits, with the numbers of part 2 of `docs/ABLATIONS.md`.
- README and model card, "Limits": the words that the cause of the loss under a mirrored image was not tested are replaced by what part 4 of `docs/ABLATIONS.md` measured, for models trained with mirrored frames and for the recipe trained again without them, under the mirrored image and on unchanged frames, and by its verdict: by the rule that was fixed before they were trained these models are no candidate, and they are not published. The plan of part 4 allowed an added sentence only for a candidate; section 13 says why the sentence was changed all the same. The limit of the published model stays.
- README and model card: the sentence that the input augmentation and the further updates of stage 3 were not told apart now says "for this agreement". It is about the agreement on MIMIC recordings, which part 4 did not score; under made-up changes of development recordings part 4 has runs that tell the two apart.
- `docs/ABLATIONS.md`, section 9, part 2: two cells of the tables of every number were corrected on 2026-11-28. They are ties of the last digit shown that the file stores a hair below the tie, and they had been rounded down: an Edit score of the stage-2 ensemble (+0.3 where +0.2 stood) and one end of an interval of the cut recall (+0.013 where +0.012 stood). `tools/write_ablation_results.py` now takes every number at twelve decimals before it rounds, so that a tie which the file stores a hair off itself is the tie, and it checks that this moves no other number that parts 2 and 3 print. Like the tool of part 4 it does not run under `python -O`, which would drop its checks.
- Model card, "The MIMIC agreement came with stage 3": the two numbers for the stage-2 and stage-3 seeds on 8,033 held-out MIMIC recordings are now said to be what they are, the mean over three seeds of the agreement averaged over three classes of the other classifier's table, with their intervals. The sentence read as a share of the 8,033 recordings and named one stage-2 model. The numbers are unchanged.
- README, model card and `docs/EVALUATION.md` give the number of `classify`'s rule on the test benchmark and what the read found about its probability, where they said that neither was measured there.
- README, "How it compares", and `docs/COMPARISON.md`, sections 10 and 11: the accuracy of 786 of the 800 single recordings is given as 98.3% where 98.2% stood, for STFM, ASFormer and ASFormer with the decoder, and in `docs/COMPARISON.md` also for ASFormer with the released numbers and the third seed of EchoRouter: fifteen cells. 786 of 800 is 98.25%, a tie of the last digit that the formatting had rounded down. Every cell of the README's table and of the result tables of sections 10 and 11 was compared with `docs/comparison/addendum/test.json`, and no other cell differs from ordinary rounding. No comparison changes. The tables of development data and the sentences of the documents were not gone through in that way. The table of the read for `classify` in `docs/EVALUATION.md`, which is new in this release, gives 98.3% for the same count; on the main branch it had printed 98.2% until 2026-11-30.
- README, "Results": the row of the MIMIC recordings says that its number is the mean over three classes of the other classifier's table, as the model card does. It is not a share of the 9,341 recordings.

## [1.3.1] - 2026-11-25

The model, its weights, its decoder and every published number are unchanged. This version reports one read of the test benchmark and a review of the public documents against what a journal would ask of them.

### Added

- `docs/FOLLOWUP.md`, section 9: the plan of one read of the test benchmark that would confirm the denser read-out, written before any of its numbers. `python -m echoview.evaluation.followup logits --test` writes the published models' outputs for every sample of the test benchmark, and `confirm` makes the read: it holds the published system's rows to the comparison's first read, scores the two released steps, and can afterwards only reproduce its own output.
- `python -m echoview.evaluation.followup_review` and `docs/followup/confirmation_review.json`: numbers that follow from the output of that read alone. They were added after a review of the result and are marked as not planned: the cut distance when every view change counts, an exact test of the single recordings that only one of the two systems reads right, an interval for streams and examinations at once, the distance of each read-out above the floor of its grid, and a count of the intervals that only describe.
- `tools/measure_speed.py` and `docs/speed/`: how long the published read-out and the two denser ones take. On one NVIDIA L40S a stream of 60 s takes 4.8 s, 11.9 s and 24.2 s, with at most 2.6 GiB of GPU memory.
- `docs/evaluation/development_report.json` and `docs/evaluation/test_report.json`: the reports of the development evaluation and of the test benchmark's evaluation of 2026-11-20 for the published weights, as those evaluations returned them. They hold pooled numbers only.
- `docs/DATA.md`: what EV9V's authors say about the dataset (the hospital, the machines, the patients, how the views were named), the counts that show that no session is in two splits, and how the streams of the benchmarks are built, with the change of grey levels on part of their fragments.
- `docs/EVALUATION.md`: the confusion table of the 800 single recordings, the two rules that give a recording its view, the calibration error on development data, the streams in examination order, how the system was chosen, the history of the test benchmark, why one number can carry two intervals, the measured speed, and what others can and cannot repeat.
- `docs/COMPARISON.md`, section 12: where the four other approaches come from and how close our copies come to their authors' numbers, which section 8 had promised.
- `tests/test_docs_evidence.py`: tests that hold these documents to the definition files of the package and to the stored outputs.

### Read once (2026-11-25)

- The frozen EV9V test benchmark with the two steps of `--read-every`, by the plan of `docs/FOLLOWUP.md`, section 9 (`docs/followup/confirmation.json`): both steps have nearer cuts at a cost. On the multi streams the cuts lie 0.122 s (every 0.2 s) and 0.085 s (every 0.1 s) from the view changes, where the published system's lie 0.153 s away, and segment F1 at 50% is not lower in value (0.914 and 0.921 against 0.909). The cost is in the single recordings: at both steps 784 of 800 are read right where the published system reads 785, a difference of one recording that the read cannot tell from none. The published system, its numbers and the default read-out of 0.5 s are unchanged.

### Changed

- The note and the help text of `echoview segment --read-every`, and the README, say what the read of the test benchmark found, where they said that the option was not confirmed there.
- The outputs of `echoview.evaluation.comparison` and `echoview.evaluation.followup` are written whole or not at all, so a run that is stopped while it writes leaves no file behind.
- Sentences that said more than their evidence were reworded after the review. `docs/FOLLOWUP.md` ("Corrections") and `docs/COMPARISON.md` (section 12) list theirs. No number and no rule of a plan changed.
- README and model card: the 0.909 of the test benchmark carries both of its intervals, with streams drawn and with examinations drawn. The comparison says that it was not the first read of the benchmark, that three of the four other approaches are our own training runs, and what the intervals show for the lead on A5C. The cost of the denser read-out is given with its interval. The single-recording numbers say which rule they use. The limits name the dataset and its labels, the way streams are built, the small classes and the calibration.
- Model card: the MIMIC-IV-Echo recordings that entered the choice between training recipes are 3,105 recordings of 369 patients (it said "those of 372 patients"), and the recordings of 866 further patients were read before the choice of the ensemble and were not in its rule (it said that they were used for it). What stage 3 does for another vendor's recordings is no longer stated as a cause.
- `docs/UNCERTAIN.md`: the study's commands do replace a file when they are given `--force`, and the test benchmark was read with the rule once after the study (section 9).

## [1.3.0] - 2026-11-24

### Added

- Every release from 1.2.1 on is archived on Zenodo. The README and `CITATION.cff` carry the DOI that stands for all versions, 10.5281/zenodo.24485965.
- `python -m echoview.evaluation.comparison` carries out the plan of `docs/COMPARISON.md`: `inventory` lists stored outputs, `settings` chooses decoder settings on the calibration half, and `score` builds every row and scores it with intervals by stream and by examination. Before the test benchmark is scored, the stored outputs must give every published number.
- `docs/COMPARISON.md`: the plan of a fuller comparison with the four other approaches on the test benchmark, written before anything in it is computed. It fixes the numbers for every system, the rows that give the other systems the project's decoder, the intervals and the wording of the result. Stage A of the plan (what is stored, the decoder settings chosen on the calibration half, and the selection half as a trial) is in its section 9 and in `docs/comparison/`.
- `docs/COMPARISON.md`, section 11: an addendum that answers the two comparisons the first read left open. STFM and ASFormer are run on the development benchmark, get a decoder setting by the same rule, and the test benchmark is read a second time for these two rows only. `score --earlier` compares a later output with an earlier one, number by number, and writes nothing when one differs; a read of the test benchmark now needs the first read's output.
- `docs/FOLLOWUP.md` and `python -m echoview.evaluation.followup`: three checks on development data of changes that need no training (a denser read-out, an offset on the A5C logit, EchoViewCLIP's probabilities mixed in), with the rules for calling one a candidate fixed before the numbers.
- `Ensemble.window_logits`, `probabilities_from_logits` and `window_plan` take an optional `stride`, the number of samples between two outputs. The default stays 5 and the published system is unchanged.
- `echoview segment --read-every 0.2` or `0.1`, and `Ensemble.segment(frames, stride=2)` or `stride=1`: the published models read more often, decoded with the setting the rule chose for that step on the calibration half. The option is off by default, says on every run that it is not the published system, writes its step into the version column, and does not combine with `--uncertain`.

### Read once (2026-11-24)

- The frozen EV9V test benchmark, for the comparison with the four other approaches as planned in `docs/COMPARISON.md`: stored outputs only, every system as published and, where a setting could be chosen on development data, with the project's decoder. EchoRouter has the highest segment F1 on multi streams as published (0.909). With the same decoder, EchoViewCLIP scores 0.884 and is not shown to differ from EchoRouter; EchoRouter is ahead of EchoPrime's classifier; for STFM and ASFormer the question could not be answered. EchoViewCLIP stays the best row on single recordings. The README's comparison section now shows this table.

### Read a second time (2026-11-24)

- The frozen EV9V test benchmark, for the two comparisons the first read left open (`docs/COMPARISON.md`, section 11): the same stored outputs, draws and seed, with a decoder setting for STFM and for ASFormer chosen on development data. Every number of the first read came out again. With the project's decoder, EchoRouter is ahead of STFM (0.865) and is not shown to differ from ASFormer (0.883). The README's table has the two rows.

### Studied on development data (2026-11-24)

- Three changes that need no training (`docs/FOLLOWUP.md`), each chosen on the calibration half and reported on the selection half. A read-out every 0.1 s puts the cuts 0.071 s from the view changes instead of 0.153 s and leaves segment F1 and the single recordings as they are; every 0.2 s gives 0.109 s. Both are candidates and are offered as the option above; neither is confirmed on the test benchmark. An offset between A4C and A5C and a mix with EchoViewCLIP's probabilities are not supported on development data.

### Fixed

- The comparison table of the README gave EchoPrime's macro-F1 on single recordings as 0.944. It is 0.943 (0.9435).

### Changed

- The README and `docs/DOCKER.md` say how long the self-check takes in a container without a GPU on an Apple-silicon laptop: about twenty minutes when it was measured with the 1.2.1 image.

## [1.2.1] - 2026-11-23

### Added

- `echoview --version` prints the version of the package and the name of the published system.
- `python -m echoview.evaluation.uncertain_study confirm` scores the released uncertain rule on the test benchmark and chooses nothing. It reads stored window logits, stops unless they give the benchmark's four published numbers, and never replaces its output. `docs/UNCERTAIN.md`, section 9, is the plan of that read, committed before it, and its result.

### Changed

- `CITATION.cff` carries the name EchoRouter in its title and lists Helena Li by that name.
- The quick start of the README says which Python the package needs.

### Read once (2026-11-20)

- The frozen EV9V test benchmark with the released uncertain rule, on the stored model outputs of the published ensemble: 94.5% of the samples keep a view and 2.0% of them are wrong, against 3.6% when every sample is named. The rule's tests for whole pieces are confirmed there. The gain is smaller than on the development half, and in the multi streams a plain confidence threshold leaves fewer wrong samples. The README and the model card give these numbers beside the development ones.

## [1.2.0] - 2026-11-20

### Added

- **The uncertain output.** `echoview segment --uncertain` leaves the weak parts of a stream unnamed: the 0.3 s before and after every cut, and a part whose view hangs on a weak cut or on a narrow margin between two views. Such parts come back as pieces called "uncertain". Every other sample keeps the view it has without the option, and the default output is unchanged. In Python: `system.segment(frames, echoview.uncertain.released())`. The rule was chosen and checked for the ensemble of three seeds, and the command says so when it is used with another model.
- **How the rule was found.** `docs/UNCERTAIN.md` is the plan of the study, committed before any result, followed by the choice on the EV9V calibration half and the report on the selection half. There, 92.1% of the samples keep a view and 1.0% of them are wrong, against 3.0% when every sample is named. The check passed by a small margin, and the study does not show that the rule beats a plain threshold on the model's confidence. The rule is in `echoview.reference.UNCERTAIN`.
- `echoview.evaluation.selective` scores the labelled part and the uncertain part of an output separately. `python -m echoview.evaluation.uncertain_study` runs the two steps of the study. Its output files are in `docs/uncertain/`.
- The system has a name: **EchoRouter**. `C2_ens_v1` stays the identifier of the published weights, and the weights do not change. `echoview.MODEL_NAME` holds the name.
- `tools/render_demo.py` renders a stream with the view the system gives every 0.1 s under it, as an animated WebP, a GIF or an MP4. The README opens with two streams of public EV9V recordings, run with the uncertain output.
- The README compares the system with four published approaches on the EV9V test benchmark.

### Removed

- The Docker images of versions 1.0.0 and 1.1.0 were withdrawn from the registry: they held Pillow 12.3.0. The releases themselves and their wheels stay.

### Checked on a GPU (L40S, 2026-11-20)

- The study of the uncertain output: the window logits of the published ensemble for all 1,085 development sequences, then the two commands of the study.
- A full rerun of stage 3: the three seeds trained again with this package come out within 0.004 of the published seeds on both development halves, and their ensemble, decoded with the published setting, within 0.003. The rule's own choice of the decoder setting did not repeat for the retrained ensemble; `docs/TRAINING.md` gives the numbers and what follows from them.
- The test that asserts the published development numbers on the real dataset and the published weights passes.
- Stages 1 and 2, two runs each of 750 updates with the final code: the training accuracy equals the published log's in both periods, and the mean loss differs from it by at most 2.7e-5, which is of the size of the gap between the two runs.

## [1.1.1] - 2026-11-20

### Security

- Pillow 13.0.0 instead of 12.3.0 in the pinned requirements and in the Docker images. Pillow before 13.0 has published vulnerabilities in several decoders. On Python 3.11 and newer the package now requires Pillow 13.0 or newer. `SECURITY.md` says what this means on Python 3.10, for which Pillow 13 does not exist.
- The frames are the same: under 12.3.0 and 13.0.0 the package decodes 374 JPEG frames, with and without a gamma, to identical pixels.

## [1.1.0] - 2026-11-20

### Added

- `echoview evaluate --benchmark test`: the project's frozen EV9V test benchmark, decoded once with the system's fixed setting, with 95% bootstrap intervals. Its definition file, `ev9v_test.json.gz`, names recordings by key, as the development file does.
- `echoview evaluate --save-logits FILE` keeps the window logits of a run, so that its numbers can be looked into without running the models again.

### Checked on a GPU (L40S, 2026-11-20)

- The test evaluation with the published weights gives the row the research code stored for this system: 0.9089 on multi streams, 98.1% and 0.956 on recordings. Every number and both ends of every interval are equal to the last digit.
- The frames this package decodes for the six sampling plans of stages 1 and 2 give the pixel hashes the research trainer stored, for all 180,000 windows.

### Not yet in this release

- The MIMIC-IV-Echo evaluations.
- A full rerun of stage 3 with this package and its evaluation.
- Checkpoints for stages 1 and 2.

## [1.0.0] - 2026-11-20

The repository becomes a package.

### Added

- `echoview`: inference with the published ensemble `C2_ens_v1`. Commands `selfcheck`, `classify`, `segment`, `weights` and `mimic-table`, and a Python API.
- Weights on the Hugging Face Hub in safetensors, checked against their SHA-256 on every load.
- `echoview evaluate`: the EV9V development evaluation. It reproduces the research code's numbers exactly.
- `echoview-cache` and `echoview-train`: the frame cache and the three training stages, with their recipes in `configs/`.
- Definition files that name EV9V recordings by a hash of their folder name: the development benchmark, the list of recordings and the sampling plans.
- Parity tests against stored outputs of the research code: windows, decoder, metrics, scorecard and decoder rule.
- A Docker image, `ghcr.io/williamqiuzy/echo-view-routing`, with a CPU-only variant, built from the `Dockerfile` for x86-64 and ARM. `docs/DOCKER.md` shows how to run it.
- `requirements.txt` and `requirements-dev.txt`: the pinned versions the project was checked with. A test keeps them inside the ranges of `pyproject.toml`.
- A release workflow: a version tag publishes the wheel, the source archive and the Docker images.
- Fixes from a code review before the first push: a recipe file's values are checked like command-line values; a failed download always ends with advice instead of a traceback; `echoview evaluate` checks for SciPy and the weights before its long part; the frame cache file carries a checksum; the nearest-window table no longer grows with the square of the stream length; whether a system is the reference follows from the checksums alone.

- `echoview-train --checkpoint-every N --resume` for stage 3: a run on a machine that can be switched off continues from its last checkpoint and ends where an uncut run ends, up to the difference between two uncut runs.
- The decoder-setting search of `echoview evaluate` computes the decoder's scores once per half window instead of once per threshold. The scoring part is three times faster and every number is unchanged.

### Checked on a GPU (L40S, 2026-11-18 to 2026-11-20)

- Stage 3 against the research trainer, 100 updates from the same start: the package differs from the research trainer no more than two runs of the research trainer differ.
- Stages 1 and 2 against the published training logs of seed 0, 750 updates: the same pixels (hashes of 90,000 windows), the same accuracy up to one window in 3,000, losses equal in five to eight digits. Two runs of the loop differ by as much during warm-up.
- `echoview evaluate` on the command line: 0.9594 and 0.9837 for the ensemble, as published.
- A stage-3 run killed after update 60 of 100 and continued from its checkpoint (2026-11-20): it ends as far from the uncut run as two uncut runs end from each other.

### Fixed

- Stages 1 and 2 computed some learning rates with the last binary digit different from the published runs (the cosine's fraction was multiplied by pi in another order). A test now pins the rates stored in the published log.
- The training document said a rerun of stages 1 and 2 gives the published log number for number. It does not, and cannot: one GPU kernel of the backward pass has no deterministic form. The document now gives the measured differences.

### Not yet in this release

- The EV9V test benchmark and the MIMIC-IV-Echo evaluations.
- A full rerun of stage 3 with this package and its evaluation.
- Checkpoints for stages 1 and 2.
