# Experiment results

[中文版](README.zh-CN.md) · [Overview](../README.md) · [Research report](../docs/STUDY.md) · [Reproduction](../docs/REPRODUCE.md) · [Field dictionary](#fields)

The twelve experiments below use the same Cleveland task. Transfer experiments also use the Hungarian center. **No primary ROC-AUC crossover was observed** on the tested A1 grid. See the [paired differences](figures/paired_differences.png) before interpreting the accuracy curves.

Groups A, B, C and D cover missing information and sample size, center shift, prompt design and supervised decision mechanisms, respectively. **C2** in the table means label reversal. The course uses the same code for the overall project.

| Experiment | Main evidence | Underlying data |
|---|---|---|
| A1 · Random missingness | [Performance](metrics/missingness/A1_performance.csv) · [Mean drop](metrics/missingness/A1_robustness.csv) | [Baseline predictions](predictions/baseline/) · [Simultaneous bands](statistics/A1_bands.csv) |
| A2 · MCAR, MAR, MNAR | [Figure](figures/missing_mechanisms.png) · [Metrics](metrics/missingness/A2_mechanisms.csv) | [Predictions](predictions/missing_mechanisms/) · [Mask checks](diagnostics/masks/) |
| A3 · Training size | [Heatmap](figures/training_size.png) · [Differences](metrics/sample_efficiency/A3_differences.csv) | [Scores](predictions/sample_efficiency/training_sizes.csv) · [Training subsets](metadata/splits/training_sizes.json) |
| A4 · Errors at 70% and 90% | [Counts](metrics/error_analysis/A4_counts.csv) · [Sample cases](metrics/error_analysis/A4_cases.csv) | [Paired decisions](metrics/error_analysis/A4_pairs.csv) |
| B1 · Cleveland to Hungary | [Transfer curves](figures/missingness_and_transfer.png) | [Transfer table](metrics/distribution_shift/B1_B3_transfer.csv), source = cleveland |
| B2 · Prevalence standardization | [Transfer table](metrics/distribution_shift/B1_B3_transfer.csv), standard = 1 | [Fold-level metrics](metrics/distribution_shift/B1_B3_detail.csv) |
| B3 · Hungary to Cleveland | [Transfer table](metrics/distribution_shift/B1_B3_transfer.csv), source = hungarian | [Splits](metadata/splits/baseline.json) |
| C1 · Feature semantics | [Prompt comparison](figures/prompt_ablations.png) | [Anonymous inputs](metadata/prompts/) · [Scores](predictions/ablation/) |
| C2 · Label reversal | [Direction changes](metrics/ablation/C1_C3_prompts.csv) | [Prompt quality](metrics/ablation/C1_C3_quality.csv) |
| C3 · Example count | [0, 2, 4 and 8 examples](metrics/ablation/C1_C3_prompts.csv) | [Demonstrations](metadata/prompts/examples.json) |
| D1 · Forest routing | [Imputation vs native NaN](metrics/sample_efficiency/A3_D1_performance.csv) | [Forest and LR diagnostics](predictions/interpretability/contributions_and_routing.csv) |
| D2 · Decision mechanisms | [Feature and leaf changes](metrics/interpretability/D2_mechanisms.csv) | [Fold-level metrics](metrics/interpretability/D2_detail.csv) |

<a id="extensions"></a>

## Post-hoc studies

| Study | Figures and metrics | Data and statistics |
|---|---|---|
| [A5](../docs/STUDY.md#initial) | [Figure](figures/limits/A5.png) · [Metrics](metrics/limits/A5_summary.csv) | [Predictions](predictions/limits/) · [Statistics](statistics/limits/) |
| [A5-S1–S5](../docs/STUDY.md#checks) | [Figure](figures/stability/bands.png) · [Metrics](metrics/stability/) | [Predictions](predictions/stability/) · [Statistics](statistics/stability/) |
| [A5-S6](../docs/STUDY.md#s6) | [Figure](figures/s6/s6.png) · [Metrics](metrics/s6/summary.csv) | [Predictions](predictions/s6/) · [Statistics](statistics/s6/) |
| [A6](../docs/STUDY.md#a6) | [Figure](figures/limits/A6.png) · [Metrics](metrics/limits/A6_summary.csv) | [Masks](metadata/limits/A6_masks.csv) · [Coverage](metrics/limits/A6_coverage.csv) |
| [C4](../docs/STUDY.md#c4) | [Figure](figures/calibration/decisions.png) · [Metrics](metrics/calibration/summary.csv) | [Predictions](predictions/calibration/) · [Statistics](statistics/calibration/) |

<a id="fields"></a>

## Tracing predictions and reading fields

### Trace one prediction

1. Open [baseline zero-shot predictions](predictions/baseline/zero_shot.csv). At row key 0, z0 is 22.875 and z1 is 25.75. The margin 2.875 gives label 1.
2. Look up key 0 in the [baseline masks](metadata/masks/baseline.csv), counting data lines from zero. The ID is `cleveland-1` with no hidden fields. The source line number after the hyphen starts at one. Use `from src import data` and `data.panels()[1]` to recover labels from the UCI archive.
3. Find that ID in a test list in the [fold plan](metadata/splits/baseline.json). In the [supervised scores](predictions/baseline/supervised.csv) filter by training source, fold and row. The same external record can be scored by multiple fitted models.

### Keys and fields

The first three columns of the original 14 [prediction tables](predictions/) identify training source, outer fold and prompt configuration. Blank fields mean the dimension does not apply. Zero-shot scores are shared across folds. Supervised scores use separate columns per estimator and initialization. The remaining columns retain the original decimal strings and order. The row key is local to one input table.

| Prediction group | Join on row | Additional keys |
|---|---|---|
| Baseline and transfer | [Baseline](metadata/masks/baseline.csv), zero-based row position | [Outer splits and examples](metadata/splits/baseline.json) |
| Missing mechanisms | [Mechanisms](metadata/masks/mechanisms.csv), zero-based row position | kind, rate, rep, id and fold. Nonnegative a1_row points to the same configuration's baseline row. −1 indicates scoring within A2. |
| Training size, mechanisms and prompt ablation | [Extensions](metadata/masks/extensions.csv), explicit row column inherited from A1 | [Subsets](metadata/splits/training_sizes.json) and [demonstration order](metadata/prompts/examples.json) |

Read bits as a ten-character string to preserve leading zeros. A 1 denotes a hidden field in the order in [data.py](../src/data.py). Rate is the requested percentage of eligible fields and rep identifies a masking repetition. Age is protected only in A2. The 100% condition is a consistency check.

- **Supervised models.** SVM uses an oriented margin, the others class-1 probabilities. MLP columns represent five distinct initializations. A3 columns encode model, training size and draw. LR contributions are signed changes in log odds. Forest columns record scores and fractions of trees switching leaves.
- **Qwen.** The z0 and z1 columns hold the two raw digit logits. Mass is their combined full-vocabulary probability and top is the most likely token ID. Use z1 − z0 for ordinary prompts and z0 − z1 for reversed labels. Configuration 2j uses the first k examples of set j and 2j+1 reverses them.
- **Summary tables.** In [transfer metrics](metrics/distribution_shift/B1_B3_transfer.csv), source is the training center, external the target percentage, and standard=1 matches source training prevalence. The [confidence bands](statistics/A1_bands.csv) cover A1 only. Mask standard deviation at the complete baseline is undefined because it has only one draw.
- **Repeated records.** In [paired errors](metrics/error_analysis/A4_pairs.csv), config −1 means zero-shot. In [prompt metrics](metrics/ablation/C1_C3_prompts.csv), blank flip rates indicate unmatched conditions. Repeated scores do not represent independent patients.

### A5 / A6

[All figures](figures/limits/) · [All metrics](metrics/limits/)

[Environment and hashes](metadata/limits/manifest.json) · [Log](logs/limits/run.log) · [Analysis](../src/limits.py). In A5 size=0 denotes prompts and order=−1 denotes supervised models. A6 FourL and ZeroL use C4-2L. Join original records by row.

### A5-S1–S5

[All figures](figures/stability/) · [All metrics](metrics/stability/)

- [Parameters and seeds](metadata/stability/settings.json) · [Environment and hashes](metadata/stability/manifest.json) · [Fit log](logs/stability/training.log)
- [Scores](predictions/stability/) use filenames with experiment, fold f and size n. Open with numpy.load. The ids array holds training sequences before sorting by ID. The row array joins [A5 masks](metadata/limits/A6_masks.csv). LR and RF arrays index training set, configuration and test row. S3 has one configuration per model.
- [Cell AUC files](metrics/stability/) use the same first two axes, then rate and repetition cells indexed by rate and rep. [Training resamples](statistics/stability/) store single and triples by draw and ascending rate from 0 to 90. The indices array gives fold, draw and three selected set indices. The [original A5 draws](statistics/limits/A5_deltas.npz) supply S2 and S4.

### A5-S6

[All figures](figures/s6/) · [All metrics](metrics/s6/)

Each Cleveland outer fold keeps A5 groups 0–2 and adds groups 3–19. LR and RF train on the same two negative and two positive records that Qwen sees in forward and reverse order with the normal mapping. Five folds give 85 new combinations. The groups share test records, masks and splits from A5.

- [Groups and seeds](metadata/s6/groups.csv) identify examples by fold, group and zero-based position. [Masks](metadata/s6/masks.csv) cover 0%, 30%, 50%, 60%, 70%, 80% and 90%, with one complete input and five repetitions elsewhere. Join predictions by row and read bits as a ten-character string.
- [GPU scores](predictions/s6/gpu/) contain 319,362 rows across 170 files. The filename f0_g03_d1 denotes fold 0, group 3 and reverse order. d0 denotes forward order. The positive score is z1 − z0. [CPU scores](predictions/s6/cpu.csv) contain 159,681 pairs of LR and RF probabilities shared across orders.
- [Logs](logs/s6/) retain interruptions and restarts. The final gpu.exit is 0. [Pilot runs](diagnostics/s6/) are separate. The [environment](metadata/s6/requirements.lock) and [model source](metadata/s6/model-source.json) record inference conditions. The [manifest](metadata/s6/manifest.json) preserves SHA-256 digests of 191 remote files under their published paths.

The new cohort contains additional groups, original uses [A5 details](metrics/limits/A5_detail.csv) and all pools both. The new and all arrays in bootstrap.npz index draw, rate and comparator. Counts record group multiplicities by fold. Patient weights come from the [C4 draws](statistics/calibration/patients.npz). First switches skip exact zero gaps. A −1 marks no switch. Frequencies use all 5,000 draws. [Replay log](logs/s6/analysis.log) · [Environment and hashes](metadata/s6/analysis.json)

### C4

[All figures](figures/calibration/) · [All metrics](metrics/calibration/)

- [Scores](predictions/calibration/scores.csv) include 99,687 rows with 36,057 mapping pairs. The row key points to the original mask, and bits is a string. Zero-shot uses configuration 0. Four-shot configurations 2j and 2j+1 use the first four examples of set j in forward and reverse order. Prefixes p_ and h_ mean probability and hard decision. Blanks mark unavailable mappings or inapplicable metrics.
- [Subfold assignments](metadata/calibration/subfolds.csv) · [Fitted parameters](metadata/calibration/fits.csv) · [Subfold details](metrics/calibration/supervised_detail.csv)
- [Patient draws](statistics/calibration/patients.npz) store counts columns in ids order. [Paired differences](statistics/calibration/deltas.npz) use keys such as s4_r60_L for shots, rate and method. The columns array gives metric order.

[Separate manifest](metadata/calibration/manifest.json)

## Provenance and integrity

The original A1–D2 run is dated 2026-12-15. The [parent layout](https://github.com/WinstonMeursault/LLM-ML-Boundaries/tree/b12e3211ee3f8717834306b4d06fef19984c0fb267eebac8a498460308c8aa48/results) retains the actual historical source snapshots and intermediate summaries. The [run configuration](metadata/config.json), [dependencies](metadata/requirements.lock), [search results](metadata/hyperparameters/), [pilot](diagnostics/pilot/) and [logs](logs/) accompany the data here.

The [manifest](manifest.json) records file digests and the SHA-256 and newline convention for each of 239 original prediction shards. From the project root, run `python -m src.results verify` to check published files. Follow the [CPU replay steps](../docs/REPRODUCE.md#3-cpu-only-replay) to reconstruct those shards and recompute the tables. No model download is needed for replay.
