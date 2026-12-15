# Reading the result files

[Study design](STUDY.md) · [Reproduction](REPRODUCE.md)

## Start with a single prediction

1. Open [q_zero.csv](../results/stages123/q_zero.csv). Its first row has `row=0`, `z0=22.875`, `z1=25.75`. The positive margin is 2.875, so the prediction is 1.
2. The zero-based row number points to the first data line of [inputs.csv](../results/stages123/inputs.csv). It identifies `cleveland-1`, the first line of the Cleveland source file, with no fields hidden. Use `from src import data` and load `data.panels()[1]` for ground-truth labels.
3. Look up the ID in the test lists in [plan.json](../results/stages123/plan.json). Select the matching fold's supervised or four-shot file to compare the same record. Use identifiers rather than assuming files share row positions.

## File map

| Directory | What to read |
|---|---|
| [pilot](../results/pilot/) | Development queries, example prompts, throughput and batch-size checks. Do not pool these with final results. |
| [stages123](../results/stages123/) | A1 and both center-transfer directions. Use [complete](../results/stages123/complete/) for the final tables. The supervised and forward directories are intermediate checks. |
| [a2](../results/a2/) | Missingness mechanism comparison. Its own inputs table defines row numbers. [Field audit](../results/a2/field_audit.csv) compares standardized scores for hidden and visible values. |
| [extensions](../results/extensions/) | A3, A4, C1–C3, D1 and D2. Original A1 row numbers are retained. Consult [summary](../results/extensions/summary/) for derived metrics. |

## Conventions and joins

- `bits` is a string of ten digits. Preserve leading zeros. A 1 means hidden. Column order is defined by `fields` in [data.py](../src/data.py).
- `rate` is the requested percentage of eligible fields to hide. `rep` indexes the random mask. At 0% only one mask is needed. The 100% control does not enter the primary comparisons.
- Each `ml_*.csv` column after `row` is a method and initialization. SVM uses an oriented margin, the others use class-1 probability. The five MLP runs are evaluated separately. Search files contain candidates and inner validation scores.
- For `q_*.csv`, `z0` and `z1` are raw next-token logits for the digits. `mass` is their summed probability under the full vocabulary. `top` is the highest-scoring token ID. The default margin is `z1 - z0`. Reversed mapping uses `z0 - z1`. The stored scores do not include all vocabulary logits.
- In stages123 and A2, four-shot configuration 2j uses the first four examples of set j, and 2j+1 reverses that order. In A2 a nonnegative `a1_row` points to the original row of the same named prediction shard. A value of −1 denotes new scoring or reuse within A2.
- [shift.csv](../results/stages123/complete/shift.csv) uses `source` for the training center, `external` for the target percentage and `standard=1` for prevalence standardization. [bands.csv](../results/stages123/complete/bands.csv) applies only to A1.
- [subsets.json](../results/extensions/subsets.json) lists nested draws. [examples.json](../results/extensions/examples.json) preserves exact demonstration order. The [paired errors](../results/extensions/summary/a4_pairs.csv) use config −1 for zero-shot. The [prompt summary](../results/extensions/summary/prompts.csv) leaves flip rates blank when no matched label or wording intervention applies.
- Blank mask standard deviations at the complete baseline reflect a single observation. Repeated masks, initializations, and prompts are not extra independent patients.

Output snapshots include copies of the code used for each stage. Run the entry points in `src/` and `scripts/` from the repository root. Replay checks the dataset digest and run configuration. The preparation steps also check the code and input snapshots before resuming a run.
