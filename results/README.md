# Experiment results

[中文版](README.zh-CN.md) · [Study design](../docs/STUDY.md) · [Field dictionary](../docs/FILES.md) · [Reproduction](../docs/REPRODUCE.md) · [Overview](../README.md) · [C4 post-hoc calibration](../docs/C4.md) · [A5-S6](../docs/A5-S6.md)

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

[A5-S6 · Extended matched analysis](../docs/A5-S6.md) · [Figure](figures/s6/s6.png) · [Summary](metrics/s6/summary.csv) · [Intervals and draws](statistics/s6/) · [Predictions](predictions/s6/)

[A5-S1–S5 · Stability checks](../docs/A5-stability.md) include [scores](predictions/stability/), [metrics](metrics/stability/), [draws](statistics/stability/) and [figures](figures/stability/).

[A5–A6 · Scarce labels and remaining fields](../docs/A5-A6.md) separately report post-hoc [predictions](predictions/limits/), [stratified metrics](metrics/limits/), [intervals](statistics/limits/) and [figures](figures/limits/).

The separate post-hoc study [C4 · Label calibration](../docs/C4.md) includes [scores](predictions/calibration/), [metrics](metrics/calibration/), [draws and intervals](statistics/calibration/), [figures](figures/calibration/) and its [own manifest](metadata/calibration/manifest.json).

## Provenance and integrity

The published run is dated 2026-12-15. The [parent layout](https://github.com/WinstonMeursault/LLM-ML-Boundaries/tree/b12e3211ee3f8717834306b4d06fef19984c0fb267eebac8a498460308c8aa48/results) retains the actual historical source snapshots and intermediate summaries. The [run configuration](metadata/config.json), [dependencies](metadata/requirements.lock), [search results](metadata/hyperparameters/), [pilot](diagnostics/pilot/) and [logs](logs/) accompany the data here.

The [manifest](manifest.json) records file digests and the SHA-256 and newline convention for each of 239 original prediction shards. From the project root, run `python -m src.results verify` to check published files. Follow the [CPU replay steps](../docs/REPRODUCE.md#3-cpu-only-replay) to reconstruct those shards and recompute the tables. No model download is needed for replay.
