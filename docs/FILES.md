# Reading the result files

[中文版](FILES.zh-CN.md) · [Results index](../results/README.md) · [Study design](STUDY.md) · [Reproduction](REPRODUCE.md) · [C4 post-hoc calibration](C4.md) · [A5–A6](A5-A6.md) · [A5-S1–S5](A5-stability.md) · [A5-S6](A5-S6.md)

## Trace one prediction

1. Open [baseline zero-shot predictions](../results/predictions/baseline/zero_shot.csv). At row key 0, z0 is 22.875 and z1 is 25.75. The margin 2.875 gives label 1.
2. Look up key 0 in the [baseline masks](../results/metadata/masks/baseline.csv), counting data lines from zero. The ID is `cleveland-1` with no hidden fields. The source line number after the hyphen starts at one. Use `from src import data` and `data.panels()[1]` to recover labels from the UCI archive.
3. Find that ID in a test list in the [fold plan](../results/metadata/splits/baseline.json). In the [supervised scores](../results/predictions/baseline/supervised.csv) filter by training source, fold and row. The same external record can be scored by multiple fitted models.

## Keys and fields

The first three columns of the original 14 [prediction tables](../results/predictions/) identify training source, outer fold and prompt configuration. Blank fields mean the dimension does not apply. Zero-shot scores are shared across folds. Supervised scores use separate columns per estimator and initialization. The remaining columns retain the original decimal strings and order. The row key is local to one input table.

| Prediction group | Join on row | Additional keys |
|---|---|---|
| Baseline and transfer | [Baseline](../results/metadata/masks/baseline.csv), zero-based row position | [Outer splits and examples](../results/metadata/splits/baseline.json) |
| Missing mechanisms | [Mechanisms](../results/metadata/masks/mechanisms.csv), zero-based row position | kind, rate, rep, id and fold. Nonnegative a1_row points to the same configuration's baseline row. −1 indicates scoring within A2. |
| Training size, mechanisms and prompt ablation | [Extensions](../results/metadata/masks/extensions.csv), explicit row column inherited from A1 | [Subsets](../results/metadata/splits/training_sizes.json) and [demonstration order](../results/metadata/prompts/examples.json) |

Read bits as a ten-character string to preserve leading zeros. A 1 denotes a hidden field in the order in [data.py](../src/data.py). Rate is the requested percentage of eligible fields and rep identifies a masking repetition. Age is protected only in A2. The 100% condition is a consistency check.

- **Supervised models.** SVM uses an oriented margin, the others class-1 probabilities. MLP columns represent five distinct initializations. A3 columns encode model, training size and draw. LR contributions are signed changes in log odds. Forest columns record scores and fractions of trees switching leaves.
- **Qwen.** The z0 and z1 columns hold the two raw digit logits. Mass is their combined full-vocabulary probability and top is the most likely token ID. Use z1 − z0 for ordinary prompts and z0 − z1 for reversed labels. Configuration 2j uses the first k examples of set j and 2j+1 reverses them.
- **Summary tables.** In [transfer metrics](../results/metrics/distribution_shift/B1_B3_transfer.csv), source is the training center, external the target percentage, and standard=1 matches source training prevalence. The [confidence bands](../results/statistics/A1_bands.csv) cover A1 only. Mask standard deviation at the complete baseline is undefined because it has only one draw.
- **Repeated records.** In [paired errors](../results/metrics/error_analysis/A4_pairs.csv), config −1 means zero-shot. In [prompt metrics](../results/metrics/ablation/C1_C3_prompts.csv), blank flip rates indicate unmatched conditions. Repeated scores do not represent independent patients.
