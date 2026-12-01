# Material for the project report

This folder is for the members of the project who write its report. It gathers what a report needs about the final model in one place. Everything here summarises results that this repository or the project's research records hold in full.

| File | What it holds |
|---|---|
| [FINAL_MODEL.md](FINAL_MODEL.md) | which model is the final one, where its code and weights are, its headline results, why it was kept, and the limits a report has to state |
| [TRAINING_LOG.md](TRAINING_LOG.md), [training_log.csv](training_log.csv) | loss and training accuracy of the three training stages, for each of the three seeds |
| [MIMIC_MODEL_COMPARISON.md](MIMIC_MODEL_COMPARISON.md), [mimic_model_comparison.csv](mimic_model_comparison.csv) | how the project's models agree with another classifier's view table on MIMIC-IV-Echo: the three stages, the other recipes that were tried, streams, the published system class by class, and that table as a whole set against the published system |

## Where the rest is

| Looking for | Where |
|---|---|
| How the system works | [README](../../README.md), "How it works"; [MODEL_CARD.md](../../MODEL_CARD.md) |
| Training recipes | [docs/TRAINING.md](../TRAINING.md) |
| Evaluation, the history of the test benchmark, how the system was chosen | [docs/EVALUATION.md](../EVALUATION.md) |
| Comparison with four approaches from the literature | [docs/COMPARISON.md](../COMPARISON.md) |
| Ablations, changed images and timing, the mirrored image | [docs/ABLATIONS.md](../ABLATIONS.md) |
| The uncertain output and the denser read-out | [docs/UNCERTAIN.md](../UNCERTAIN.md), [docs/FOLLOWUP.md](../FOLLOWUP.md) |
| Weights and the stage-3 training logs | Hugging Face Hub, `WilliamQiu123/echo-view-routing` |

## Three rules for quoting a number

1. **Call every MIMIC number agreement, never accuracy.** The reference there is the output of another view classifier, which has no A5C and no SC4C class.
2. **Say that the EV9V test benchmark is not an untouched test set** wherever a number of it is quoted.
3. **Round from the count when a number is a tie of its last digit.** STFM and ASFormer read 786 of the 800 single recordings of the test benchmark right, which is 98.25%. The comparison tables of this repository printed it as 98.2% up to release 1.3.1 and give 98.3% from release 1.3.2 on. Write 98.25% or the count.
