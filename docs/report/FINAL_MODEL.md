# The final model

The project's final model is the published EchoRouter with the weights `C2_ens_v1`. It has been the project's reference system since 2026-11-13, and its weights have not changed since release 1.0.0. The studies on development data of 2026-11-26 to 2026-11-28 ([docs/ABLATIONS.md](../ABLATIONS.md)) found no version that should replace it.

## What it is

- **Window model.** torchvision's MViTv2-S video encoder with a 512-d projection, a second input stem that marks the requested frame, and a linear head for five views: PLAX, PSAX, A4C, A5C and SC4C. It has 34.6 million parameters. It reads 16 frames at 10 frames per second and gives one prediction every 0.5 s.
- **Ensemble.** Three training seeds of that network. Their probabilities are averaged.
- **Decoder.** A change-point decoder cuts a stream into segments. Its setting is a half window of 7 samples (0.7 s), a threshold of 0.1738 and a suppression radius of 5 samples.
- **Training.** EV9V training recordings only, 3,364 of them, in three stages. Stage 1 starts from the EchoPrime video encoder and trains with cross-entropy. Stage 2 adds a smoothing penalty between neighbouring windows. Stage 3 adds random input changes for 1,500 further updates. The recipes are in [docs/TRAINING.md](../TRAINING.md) and the logs in [TRAINING_LOG.md](TRAINING_LOG.md).

## Where it is

| What | Where |
|---|---|
| Code | this repository. The [README](../../README.md) has the installation and the commands |
| Weights | Hugging Face Hub, `WilliamQiu123/echo-view-routing`. One folder per seed, `C2_s0/`, `C2_s1/` and `C2_s2/`, each with `model.safetensors`. `decoder.json` at the top is the decoder setting of the ensemble. `echoview` downloads the weights on first use and checks their SHA-256 |
| Start weights of stage 3 | the same Hub repository, `training/stage2_s*.pt` |
| Archived releases | The DOI [10.5281/zenodo.24485965](https://doi.org/10.5281/zenodo.24485965) stands for all versions and leads to the newest one. Each release from 1.2.1 on has a DOI of its own on that page; release 1.3.1 has 10.5281/zenodo.24545393 |

## Headline results

| Data | What was measured | Result |
|---|---|---|
| EV9V development halves, multi streams | segment F1 at 50% overlap, selection half and calibration half | 0.959 and 0.984 |
| EV9V frozen test benchmark, 120 multi streams | segment F1 at 50% overlap | 0.909 (95% interval 0.872 to 0.944, with examinations drawn) |
| EV9V frozen test benchmark, 800 single recordings | accuracy and macro-F1 of the view that most decoded samples carry | 98.1% (785 recordings) and 0.956. `echoview classify` uses another rule and reads 786 right |
| MIMIC-IV-Echo, 9,341 recordings of 1,001 patients | agreement with another classifier's table, mean over its three standard classes | 95.8% (95.2 to 96.3) |
| MIMIC-IV-Echo, 1,139 streams of 988 of those patients | segment F1 at 50% overlap against that table | 0.882 (0.870 to 0.894) |

- **Segment F1 at 50%** counts a predicted segment as right when it has the view of a reference segment and overlaps it with an intersection over union of at least 0.5. F1 is then taken over the segments.
- **95.8% is not a share of the 9,341 recordings.** It is the mean of the agreement in three classes of the other classifier's table, PLAX_LV, PSAX_non_zAV and A4C_general, which hold 7,388 of the 9,341 recordings. Over all 9,341 recordings the two models name the same view for 93.9%. Every MIMIC percentage of single recordings below is this mean over three classes.

## Why this model

### Against four approaches from the literature

On the EV9V frozen test benchmark, multi streams, segment F1 at 50%:

- **Each system with its own way of decoding.** EchoRouter has the highest value, 0.909. EchoViewCLIP, STFM and ASFormer have 0.867, 0.859 and 0.856. EchoPrime's view classifier, read frame by frame, has 0.496.
- **Every system with EchoRouter's decoder.** EchoRouter is ahead of STFM (0.865) and of EchoPrime's classifier (0.851). It is not shown to differ from EchoViewCLIP (0.884) and from ASFormer (0.883). It is behind none.
- **Single recordings.** EchoViewCLIP has the highest accuracy, 98.9% against 98.1%. The difference is not shown: -0.8 points, with a 95% interval of -1.7 to +0.1.
- **What a report has to say with it.** The project ran all four systems itself. It trained STFM, ASFormer and EchoViewCLIP itself with the authors' code on EV9V's training recordings, one run each. "Its own way of decoding" is that system's decoding on the project's streams, not a number from its paper.

The full tables are in the README, "How it compares", and in [docs/COMPARISON.md](../COMPARISON.md).

### Against the project's own stage 2

Each row compares the same data and the same kind of system on both sides.

| Compared | Stage 2 | Stage 3 |
|---|---|---|
| EV9V development, selection half, multi streams, three seeds averaged, segment F1 at 50% | 0.962 | 0.959 (the published system) |
| EV9V test benchmark, multi streams, mean of the single seeds, segment F1 at 50% | 0.916 | 0.912 |
| MIMIC, earlier held-out patients, three seeds averaged, agreement | 88.7% | 94.8%, higher by 6.1 points (5.2 to 7.0) |
| MIMIC, earlier held-out patients, mean of the single seeds, agreement | 84.7% | 94.6%, higher by 9.9 points (9.1 to 10.7) |
| MIMIC, streams of those patients, three seeds averaged, segment F1 at 50% | 0.559 | 0.876, higher by 0.318 (0.295 to 0.340) |
| MIMIC, streams of those patients, mean of the single seeds, segment F1 at 50% | 0.513 | 0.869, higher by 0.356 (0.340 to 0.374) |

- **On EV9V no difference is shown.** On the selection half the difference is -0.003 with an interval that includes zero. The calibration half is where each decoder setting was chosen, so the two stages are compared on the selection half. On the test benchmark the paired difference of every seed has an interval that includes zero. The three stage-2 seeds were never run as one system on the test benchmark.
- **On another vendor's recordings stage 3 agrees with the other classifier far more often.** As systems, with three seeds averaged, the two stages are 6.1 points apart. The means of the single seeds are 9.9 points apart, because a single seed of stage 2 is unsteady on these recordings and the average of three is better.
- **The published system has 95.8% and 0.882 on the new patients, which were read on 2026-11-13.** Stage 2 was not run on those patients, so these two numbers cannot be set beside the stage-2 column.

A report should say this plainly: on EV9V stage 3 is not shown to be more accurate than stage 2. What it adds is robustness. It agrees with another classifier far more often on another vendor's recordings, and its segment F1 is far higher under strong added noise and strong blur: noise with a spread of 25 grey levels, a blur of 2 pixels ([docs/ABLATIONS.md](../ABLATIONS.md), section 9). Under a blur of 1 pixel no difference is shown. [MIMIC_MODEL_COMPARISON.md](MIMIC_MODEL_COMPARISON.md) has the MIMIC numbers in full.

### Other versions that were not kept

| Version | What was measured | Verdict |
|---|---|---|
| Stage 3 trained with mirrored frames | Against the same recipe trained again without a mirror: 0.903 against 0.737 under a mirrored image, and 0.943 against 0.957 on unchanged frames (EV9V development, selection half). The published system has 0.730 and 0.959 | not a candidate by the rule that was fixed before it was trained ([docs/ABLATIONS.md](../ABLATIONS.md), section 13) |
| A read-out every 0.1 s | On the EV9V test benchmark its cuts lie 0.085 s from the view changes, where the published system's lie 0.153 s away. It reads 784 of the 800 single recordings right, where the published system reads 785. Its segment F1 is not lower in value, 0.921 against 0.909, and the plan tested no more than that | nearer cuts at a cost; an option, off by default ([docs/FOLLOWUP.md](../FOLLOWUP.md), section 9) |
| Six models averaged: the three stage-3 seeds and three models of another recipe | On the MIMIC streams of the new patients it has 0.891, which is 0.009 higher than the published system (0.003 to 0.014). It was never run on the EV9V test benchmark | kept the three seeds on 2026-11-13: the gain is small, it shows on streams only, and it costs six forward passes |

### How the three seeds came to be run as one system

A rule that was committed beforehand compared single models and ensembles. The three stage-3 seeds as one system and one other candidate were tied until its last step, the recall of the four-chamber view on CAMUS. The project's own report calls that last step inside the noise of a rerun. The owner of the project then decided for the three seeds. So a report can say that the rule named the three seeds. It should not say that the rule showed them to be better than the other candidate ([docs/EVALUATION.md](../EVALUATION.md), "How the system was chosen").

## Limits to state in a report

- **The EV9V test benchmark is not an untouched test set.** The project scored models on it many times in its early development ([docs/EVALUATION.md](../EVALUATION.md), "The history of the test benchmark").
- **Every MIMIC number is agreement between two models, not accuracy.** MIMIC-IV-Echo has no reader's view labels, and the other classifier has no A5C and no SC4C class.
- **A mirrored image is a large loss.** On EV9V development data the segment F1 falls from 0.959 to 0.730, and `echoview classify` misreads 18 of 284 single recordings where it misreads 1 on unchanged frames.
- **Five views only.** A recording of any other view is given one of the five, and the model's own probability does not tell such a recording apart. Table 5c of [MIMIC_MODEL_COMPARISON.md](MIMIC_MODEL_COMPARISON.md) shows which views the published system gives to MIMIC recordings whose class in the other classifier's table is none of the three views that the two models share. That table has no A5C and no SC4C class, so some of those recordings may show one of the five views.
- **The weights fall under EchoPrime's Academic Software License.** They are for academic and nonprofit research, not for commercial use, and the project asks not to redistribute them.

## Citing

- Every release from 1.2.1 on is archived with a DOI. Three things that this folder quotes are in the archive from release 1.3.2 on, and not in that of release 1.3.1: the read of the test benchmark for `echoview classify` (786 of 800), [docs/ABLATIONS.md](../ABLATIONS.md), and this folder itself. Cite release 1.3.2 or a later one for them.
- [README.md](README.md) in this folder has three rules for quoting a number.
