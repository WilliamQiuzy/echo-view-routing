# Training log of the published models

`training_log.csv` holds the loss and the training accuracy of the three training stages, for each of the three seeds: 150 rows. The recipes of the stages are in [docs/TRAINING.md](../TRAINING.md).

| Column | Meaning |
|---|---|
| `stage`, `seed` | the training stage (1, 2, 3) and the training seed (0, 1, 2) |
| `update` | the update at which the row ends |
| `updates_summarised`, `windows_summarised` | how many updates and how many training windows the row covers |
| `loss` | the mean training loss over the row |
| `cross_entropy` | the cross-entropy part of the loss, where the log has it |
| `train_accuracy` | the share of the row's training windows whose view was right |
| `lr_encoder`, `lr_head` | the learning rates at the last update of the row: of the encoder, and of the marker stem and the head |
| `source` | where the row comes from |

## How to read it

- **A row covers 375 updates in stages 1 and 2 and 50 updates in stage 3.** Stages 1 and 2 have 3,750 updates of 8 windows each, stage 3 has 1,500 updates of 32 windows.
- **The loss is not the same quantity in the three stages.** Stage 1 is the cross-entropy. Stage 2 is the cross-entropy plus 0.15 times the smoothing penalty between neighbouring windows. Stage 3 has the objective of stage 2 on inputs with random changes, and its log has no separate cross-entropy. Do not compare the loss of one stage with that of another.
- **The first row of stages 1 and 2 is with the encoder frozen.** Only the marker stem and the head train for the first 375 updates, which is why stage 1 starts at an accuracy of 25 to 28%.
- **The training accuracy of stage 3 is on changed inputs.** It cannot be compared with that of stage 2.
- **Learning rates.** The summaries of stage 2 give them for the last row only.

## First and last row of each stage

| Stage | First logged span (updates) | Loss by seed | Training accuracy by seed (%) | Last logged span (updates) | Loss by seed | Training accuracy by seed (%) |
|---|---|---|---|---|---|---|
| Stage 1 | 1 to 375 | 1.601 / 1.575 / 1.623 | 27.8 / 28.0 / 25.3 | 3,376 to 3,750 | 0.235 / 0.223 / 0.180 | 93.6 / 93.3 / 94.7 |
| Stage 2 | 1 to 375 | 0.675 / 0.627 / 0.653 | 94.2 / 95.0 / 93.5 | 3,376 to 3,750 | 0.356 / 0.326 / 0.352 | 94.8 / 95.8 / 94.6 |
| Stage 3 | 1 to 50 | 0.409 / 0.420 / 0.417 | 92.6 / 92.3 / 93.4 | 1,451 to 1,500 | 0.348 / 0.344 / 0.355 | 95.1 / 95.1 / 94.9 |

The loss and the accuracy are given by seed: seed 0 / seed 1 / seed 2.

## Where the logs come from

- **Stage 3.** The rows are the trainer's own log of each published seed: `C2_s<seed>/train_log.jsonl` in the weights repository on the Hugging Face Hub (`WilliamQiu123/echo-view-routing`). `config.json` in the same folder holds every option of the run.
- **Stages 1 and 2.** The rows are the summaries of every 375 updates in the project's research records. Those records hold no finer log. For stage 2 a summary stores the training accuracy as two shares, of windows inside one recording and of windows of built streams, 1,500 windows each. The `train_accuracy` here is the two put together.
- **Decoder settings.** `C2_s<seed>/decoder.json` in the weights repository is the setting of that seed when it is run alone (half windows 7, 5 and 5). The published system averages the three seeds and uses one setting, half window 7 and threshold 0.1738, which is `decoder.json` at the top of that repository.
