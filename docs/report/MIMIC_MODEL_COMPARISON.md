# The project's models on MIMIC-IV-Echo: the main comparisons in one place

The numbers of this document were produced by the project's research code on a credentialed copy of MIMIC-IV-Echo and written here by a script from its pooled result files (2026-11-30). `mimic_model_comparison.csv` holds every agreement, F1 value, difference and cross-table count of this document unrounded. The counts of recordings, patients, streams and view changes are not repeated there. An empty interval in the CSV means that this document shows none, not that the result files have none. A share is stored as a fraction there and shown in percent here. A tie of the last digit shown is rounded away from zero. Its column `table` says where a number stands: in a table, in the last section (`closing`), or in the section "Not in this document" (`not in a table`). The notes quote a few numbers from the reports of the rounds, and the descriptions of the systems give their update counts: those were typed by hand.

## Read this first

- **Every number here is agreement between two models, not accuracy.** MIMIC-IV-Echo has no reader's view labels. The reference is a table of another view classifier's output ("v4") with eleven classes. It has no A5C and no SC4C class.
- **In scope** means a recording whose class in that table is one of the three views that the table and the project share: PLAX (classes PLAX_LV, PLAX_zAV), PSAX (PSAX_non_zAV, PSAX_zAV) and A4C (A4C_general, A4C_RV_focused). All other recordings are out of scope here.
- **The headline measure of the rounds** is the unweighted mean of the agreement over three classes of the table, PLAX_LV, PSAX_non_zAV and A4C_general ("the three standard classes"). It is not a share of all recordings. "Strict" counts the table's view only. "With A5C counted as A4C" also counts an A5C answer for a recording that the table calls A4C.
- **A stream** is the in-scope recordings of one study joined in file order. Segment F1@50 counts a predicted segment as right when it overlaps a segment of the table with the same view by at least 50% (intersection over union).
- **Three groups of patients.** No MIMIC recording was used to train any model.
  - *Development patients*: 3,105 in-scope recordings of 369 patients, 2,414 of them in the three standard classes. These recordings were the yardstick of the rule that chose the recipe of stage 3: among the recipes that were eligible on EV9V the highest agreement here was to win. In the end stage 3 alone was eligible.
  - *Earlier held-out patients*: 8,033 in-scope recordings of 866 patients, 6,393 in the three standard classes. They were read once for the chosen recipe on 2026-11-12. The level of stage 2 on them was known before, and they were read again in the next round, before the three seeds were chosen to run as one system.
  - *New patients*: 9,341 in-scope recordings of 1,001 patients, 7,388 in the three standard classes. They played no part in any choice. The published system and its decoder were fixed before they were read, once, on 2026-11-13. These are the two MIMIC rows of the README.
- **Intervals** are 95%, with whole patients drawn 2,000 times. Most cells without an interval have none in the result files. The exceptions are left out to keep the text readable: in table 3a the result files hold intervals for the single seeds and for the means of the seeds of stage 2, stage 2 with matched grey levels, stage 3, E1 and D1; they hold intervals for the single seeds of the earlier held-out patients that the last section quotes; and a number that is repeated from another table has its interval there (the numbers of the last section).
- **The published system** is the three seeds of stage 3 with their probabilities averaged (identifier `C2_ens_v1`, release 1.3.1).

## The systems

| Name here | What it is |
|---|---|
| Stage 1 | from the EchoPrime encoder, cross-entropy (the Ordered arm of round V01 in the project's research records) |
| Stage 2 | stage 1 continued with the smoothing penalty between neighbouring windows (arm A of round A08 in the project's research records) |
| Stage 2 + grey levels matched | the stage-2 models, each recording's grey levels mapped onto EV9V's by rank; nothing trained |
| Stage 3 | stage 2 continued for 1,500 updates with input changes (C2 in the project's research records and in the names of the weight folders); its three seeds are the published models |
| E1 | from the EchoPrime encoder with cross-entropy and the input changes, 3,000 updates, no stage 1 or 2 |
| C1 | stage 2 continued with cross-entropy and the input changes, 1,500 updates |
| EA | E1 continued with the stage-2 objective and the input changes, 1,500 updates |
| D1 | stage 3's recipe with 3,000 updates and an anchor on the frozen stage-2 model |
| E2 | E1 with an anchor on the frozen stage-2 model |
| Six models | the three stage-3 seeds and the three E1 seeds, probabilities averaged |

Only stage 3 was chosen. The published weights are its three seeds, and the three stage-2 models they start from are provided for retraining. E1, C1, EA, D1 and E2 were other recipes of the same two rounds and have no published weights.

- In the first round a recipe had to stay close to stage 2 on both EV9V development halves. Stage 3 was the only recipe that did, among stage 3, E1, C1, EA and D1 ([docs/EVALUATION.md](../EVALUATION.md), "How the system was chosen").
- E2 was trained after that choice. In the second round's rule it was eligible and E1 was not. E2 and the three stage-3 seeds run as one system were tied until the rule's last step, the four-chamber recall on CAMUS, which took the three seeds. The round's own report calls that last step inside the noise of a rerun and says that the rule's preference between the two is not a robust ranking. The owner of the project then decided for the three seeds.

## 1. Single recordings: agreement on the three standard classes, strict, in percent

**Table 1a. Development patients.** A seed's number is one model. "Three seeds averaged" is one system: the probabilities of the three seeds are averaged and the largest wins.

| System | Seed 0 | Seed 1 | Seed 2 | Mean of the seeds | Three seeds averaged |
|---|---|---|---|---|---|
| Stage 1 | 60.6 | 64.1 | 84.1 | 69.6 | 76.3 |
| Stage 2 | 81.1 | 86.1 | 91.7 | 86.3 | 90.0 |
| Stage 2 + grey levels matched | 93.9 | 93.6 | 95.1 | 94.2 | 95.1 |
| Stage 3 | 95.5 | 96.1 | 95.6 | 95.8 | 95.9 |
| E1 | 95.8 | 95.9 | 95.4 | 95.7 | not scored |
| C1 | 94.7 | 95.4 | 94.9 | 95.0 | not scored |
| EA | 96.2 | 96.4 | 96.2 | 96.2 | not scored |
| D1 | 95.6 | 96.3 | 95.8 | 95.9 | 96.0 |
| E2 | 95.7 | 96.0 | 95.6 | 95.8 | 96.1 |

The first round's report in the project's research records prints 95.7 for stage 3 and 96.3 for EA in its table of candidates. Those equal the mean of the seed values after each was rounded. The mean of the stored values is what stands here.

The numbers of this table were computed in two kinds of arithmetic: those of EA, D1, E2 and the single seeds of stage 3 in bfloat16, those of stage 1, stage 2, E1 and C1 in float32 with TF32. The result file of stage 3's averaged number does not record which. The first round's report says of the two that no decision changed on 1,920 windows.

**Table 1b. Earlier held-out patients and new patients.**

| System | Earlier held-out patients: mean of the seeds | three seeds averaged | difference from stage 2 (mean of the seeds, points) | New patients: mean of the seeds | averaged |
|---|---|---|---|---|---|
| Stage 2 | 84.7 [83.7, 85.8] | 88.7 [87.7, 89.9] | baseline | not run | not run |
| Stage 2 + grey levels matched | 93.0 [92.2, 93.7] | 93.5 [92.7, 94.2] | +8.2 [+7.4, +9.0] | not run | not run |
| Stage 3 | 94.6 [94.0, 95.3] | 94.8 [94.2, 95.5] | +9.9 [+9.1, +10.7] | 95.6 [95.1, 96.1] | 95.8 [95.2, 96.3] |
| E1 | 94.7 [94.0, 95.3] | 94.6 [94.0, 95.3] | +9.9 [+9.1, +10.8] | not run | not run |
| E2 | 94.7 [94.0, 95.3] | 94.8 [94.2, 95.4] | not scored against stage 2 | not run | not run |
| Six models | not run | not run | not run | not applicable | 95.8 [95.3, 96.3] |

- **The two stages as systems.** With the three seeds averaged on both sides, stage 3 minus stage 2 is +6.1 [+5.2, +7.0] points on the earlier held-out patients. The difference of the means of the seeds, in the table, is larger because a single seed of stage 2 is weaker than the three seeds averaged as one system.
- Stage 1 was run on the development patients only.
- The E2 row comes from a second read of the earlier held-out patients in the next round. The other rows come from the first read.
- "Stage 2 + grey levels matched" trains nothing. Matching the grey levels repairs most of the gap of stage 2 on these recordings. The round's own check on EV9V found that grey level is not the whole cause: changing the grey levels of EV9V recordings did not reproduce the failure.

**Table 2. Earlier held-out patients, class by class, in percent.** Strict, except for the last column.

| Class of the other classifier's table | Recordings | Stage 2 by seed | Stage 2, three seeds averaged | Stage 3 by seed | Stage 3, three seeds averaged (the published system) | the same with A5C counted as A4C |
|---|---|---|---|---|---|---|
| PLAX_LV | 2,749 | 55.8 / 84.0 / 89.6 | 85.5 [83.5, 87.7] | 94.9 / 95.6 / 95.0 | 95.5 [94.6, 96.4] | 95.5 [94.6, 96.4] |
| PSAX_non_zAV | 1,452 | 91.6 / 85.7 / 92.8 | 91.8 [90.0, 93.5] | 96.1 / 96.1 / 95.4 | 96.1 [95.0, 97.2] | 96.1 [95.0, 97.2] |
| A4C_general | 2,192 | 91.1 / 82.3 / 89.6 | 88.9 [87.2, 90.4] | 93.1 / 92.7 / 92.6 | 92.7 [91.4, 94.0] | 99.4 [99.0, 99.8] |
| PLAX_zAV | 330 | 21.2 / 55.5 / 63.6 | 50.6 [45.0, 56.3] | 83.3 / 94.8 / 86.7 | 91.2 [87.9, 94.3] | 91.2 [87.9, 94.3] |
| PSAX_zAV | 628 | 90.9 / 80.1 / 88.7 | 88.1 [85.2, 90.7] | 95.9 / 94.7 / 94.4 | 95.7 [93.9, 97.3] | 95.7 [93.9, 97.3] |
| A4C_RV_focused | 682 | 80.5 / 57.5 / 77.3 | 75.7 [72.1, 79.0] | 81.7 / 80.8 / 82.1 | 82.0 [78.8, 84.9] | 95.6 [93.7, 97.3] |

## 2. Streams: segment F1@50 against the other classifier's table

**Table 3a. Development patients:** 384 streams of 366 patients with 812 view changes. Every model is decoded with the setting that the project's rule chose for it on the EV9V calibration half.

| System | Segment F1@50 by seed | Mean of the seeds | Three seeds averaged, one decoder setting | Middle sample right, mean of the seeds (%) | Decoder half windows of the seeds |
|---|---|---|---|---|---|
| Stage 1 | 0.386 / 0.370 / 0.587 | 0.448 | not scored | 50.0 | 9 |
| Stage 2 | 0.455 / 0.444 / 0.630 | 0.510 | 0.561 [0.520, 0.598] | 59.2 | 7, 9 |
| Stage 2 + grey levels matched | 0.791 / 0.792 / 0.830 | 0.804 | not scored | 87.0 | 7, 9, 11 |
| Stage 3 | 0.884 / 0.875 / 0.873 | 0.877 | 0.889 [0.871, 0.908] | 92.4 | 5, 7 |
| E1 | 0.899 / 0.885 / 0.888 | 0.891 | 0.898 [0.880, 0.916] | 94.5 | 5, 7 |
| C1 | 0.856 / 0.866 / 0.859 | 0.861 | not scored | 92.3 | 5 |
| EA | 0.910 / 0.871 / 0.880 | 0.887 | not scored | 94.9 | 7, 9 |
| D1 | 0.850 / 0.885 / 0.876 | 0.870 | 0.889 [0.870, 0.909] | 92.8 | 5 |

**Table 3b. Earlier held-out patients:** 1,010 streams of 857 patients with 2,097 view changes.

| System | Segment F1@50, mean of the seeds | Three seeds averaged, one decoder setting | Mean of the seeds with A5C counted as A4C | Middle sample right, mean of the seeds (%) | Segment F1@50, mean of the seeds, difference from stage 2 |
|---|---|---|---|---|---|
| Stage 2 | 0.513 [0.494, 0.532] | 0.559 [0.535, 0.583] | 0.535 [0.515, 0.555] | 59.4 [57.9, 61.1] | baseline |
| Stage 2 + grey levels matched | 0.798 [0.784, 0.812] | not scored | 0.857 [0.844, 0.871] | 87.1 [86.0, 88.2] | +0.286 [+0.270, +0.302] |
| Stage 3 | 0.869 [0.857, 0.881] | 0.876 [0.863, 0.889] | 0.917 [0.907, 0.928] | 92.1 [91.4, 92.9] | +0.356 [+0.340, +0.374] |
| E1 | 0.875 [0.863, 0.887] | 0.878 [0.865, 0.891] | 0.929 [0.918, 0.938] | 93.7 [93.0, 94.3] | +0.363 [+0.344, +0.381] |

With the three seeds averaged on both sides, stage 3 minus stage 2 is +0.318 [+0.295, +0.340].

**Table 3c. New patients:** 1,139 streams of 988 patients with 2,443 view changes. This comparison was planned before these patients were read.

| System | Segment F1@50 | with A5C counted as A4C | Middle sample right (%) | View changes matched (%) | Samples absorbed (%) | Samples misread (%) |
|---|---|---|---|---|---|---|
| Stage 3, single seeds, each with its own decoder setting (mean of the three) | 0.873 [0.863, 0.884] | 0.926 [0.916, 0.934] | 93.0 | 90.7 | 2.3 | 4.5 |
| Stage 3, three seeds averaged (the published system) | 0.882 [0.870, 0.894] | 0.935 [0.925, 0.943] | 93.7 | 92.1 | 1.8 | 4.3 |
| Six models | 0.891 [0.880, 0.902] | 0.944 [0.935, 0.952] | 94.1 | 93.0 | 1.6 | 4.1 |

The single seeds score 0.8750 / 0.8696 / 0.8755.

| Difference | Segment F1@50 | with A5C counted as A4C |
|---|---|---|
| The published system minus the single seeds | +0.0089 [+0.0040, +0.0136] | +0.0090 [+0.0054, +0.0128] |
| Six models minus the single seeds | +0.0175 [+0.0121, +0.0230] | +0.0181 [+0.0138, +0.0226] |
| Six models minus the published system | +0.0086 [+0.0034, +0.0140] | +0.0090 [+0.0046, +0.0137] |

- The first difference was the planned question, and its interval lies above zero.
- The six models score higher than the published system on streams. The project kept the three seeds (decision of 2026-11-13): the gain is small, it shows on streams only, and it costs six forward passes.

## 3. The published system on the new patients, class by class

**Table 4a. Agreement in percent.**

| Class of the other classifier's table | Recordings | Single seeds, strict | Published system, strict | Published system with A5C counted as A4C | Six models, strict |
|---|---|---|---|---|---|
| PLAX_LV | 3,206 | 95.5 / 95.8 / 95.9 | 95.8 [94.9, 96.6] | 95.8 [94.9, 96.6] | 96.1 [95.3, 96.9] |
| PSAX_non_zAV | 1,683 | 97.4 / 97.3 / 96.7 | 97.4 [96.6, 98.1] | 97.4 [96.6, 98.1] | 97.4 [96.7, 98.2] |
| A4C_general | 2,499 | 94.0 / 93.8 / 94.2 | 94.1 [93.0, 95.2] | 99.9 [99.7, 100.0] | 94.0 [92.9, 95.1] |
| PLAX_zAV | 413 | 86.9 / 93.7 / 88.4 | 92.3 [89.7, 94.8] | 92.3 [89.7, 94.8] | 93.9 [91.7, 96.2] |
| PSAX_zAV | 710 | 96.3 / 95.8 / 95.6 | 95.9 [94.2, 97.3] | 95.9 [94.2, 97.3] | 96.3 [94.8, 97.7] |
| A4C_RV_focused | 830 | 78.0 / 77.0 / 79.4 | 77.8 [73.8, 81.6] | 94.6 [92.6, 96.2] | 78.2 [74.3, 81.9] |

The three seeds give one view on 97.5 [97.1, 97.8]% of these recordings.

**Table 4b. Where the published system sends the recordings of each class (counts).**

| Class of the other classifier's table | PLAX | PSAX | A4C | A5C | SC4C |
|---|---|---|---|---|---|
| PLAX_LV | 3,071 | 44 | 42 | 6 | 43 |
| PSAX_non_zAV | 22 | 1,639 | 4 | 3 | 15 |
| A4C_general | 0 | 3 | 2,351 | 145 | 0 |
| PLAX_zAV | 381 | 17 | 1 | 14 | 0 |
| PSAX_zAV | 12 | 681 | 5 | 9 | 3 |
| A4C_RV_focused | 2 | 26 | 646 | 139 | 17 |

## What these tables support, and what they do not

- Stage 3 agrees with the other classifier far more often than stage 2 on another vendor's recordings: on the development patients and on the earlier held-out patients, and there in every seed. Stage 2 was not run on the new patients.
- The seeds of stage 2 differ widely from each other on these recordings (81.1 to 91.7% on the development patients, 79.5 to 90.7% on the earlier held-out patients). The seeds of stage 3 do not (95.5 to 96.1% and 94.3 to 94.8%).
- Running the three seeds as one system adds little on single recordings. On streams it adds a small gain, which was confirmed on the new patients.
- On the new patients the published system reads 572 of the 9,341 recordings as another view than the table. So it gives the table's view for 93.9% of all these recordings, where the mean over the three standard classes is 95.8%. 284 of the 572 are A4C recordings that it calls A5C, a view the table does not have. The classes with the lowest agreement are A4C_RV_focused and PLAX_zAV.
- None of this is accuracy. A recipe that is chosen for agreement with another classifier is chosen to agree with that classifier.
- The outputs of the two models for single recordings are restricted data and are not published. `echoview mimic-table` writes EchoRouter's table on a credentialed copy of MIMIC-IV-Echo.

## Not in this document

- The other classifier's table set against the published system on every recording that was processed, in scope and out of scope, with the views that the system gives to recordings outside its five.
- E2 and the six models on the streams of the development patients and of the earlier held-out patients; four further recipes of the two rounds; the decoder study of the second round. They are in the reports of the two rounds in the project's research records, which are not public.
- Stage 2 with matched grey levels and a 1.25 times wider crop: 93.7 [93.0, 94.4]% on the earlier held-out patients (mean of the seeds).
- The first run of stage 2 on MIMIC, before the two rounds.
