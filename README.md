# LLM-ML-Boundaries

[中文说明](docs/README.zh-CN.md) · [Study design](docs/STUDY.md) · [Reproduction](docs/REPRODUCE.md) · [Results index](results/README.md) · [Field dictionary](docs/FILES.md) · [C4 post-hoc calibration](docs/C4.md)

**When clinical fields disappear, does a prompted language model overtake a classifier trained on the same task?** On the Cleveland subset of UCI Heart Disease, neither zero-shot nor four-shot Qwen3.5-4B overtook logistic regression or random forest in ROC-AUC at any of the ten tested missingness levels.

The most surprising result was a disagreement between metrics. With four examples, Qwen's accuracy rose from **52.9% to 55.3%** as missingness increased from 0% to 90%. Over the same range, its false negative rate rose from **3.6% to 86.1%**. The model switched from overpredicting positive cases to missing most of them.

![ROC-AUC and prediction bias across missingness and two transfer directions](results/figures/missingness_and_transfer.png)

## Main comparison

Five-fold out-of-fold predictions on 303 Cleveland records. Training records and demonstrations stay complete. Each test record loses fields under nested random masks. The numbers are mean ROC-AUC across folds, mask repetitions and applicable prompt configurations.

| Method | Complete | 50% missing | 90% missing |
|---|---:|---:|---:|
| Logistic regression | 0.8802 | 0.7736 | 0.6277 |
| Random forest | 0.8691 | 0.7687 | 0.6241 |
| Qwen3.5-4B · zero-shot | 0.7361 | 0.5881 | 0.4746 |
| Qwen3.5-4B · four-shot | 0.7903 | 0.6373 | 0.4823 |

All 40 upper bounds for Qwen minus baseline were below zero under the study's approximate 95% simultaneous bands. The 5,000 paired bootstrap draws hold fitted models, masks and demonstrations fixed. The comparison concerns these particular workflows, with different amounts of labeled data. It does not establish a general ranking of model families.

[All eight classifiers](results/metrics/missingness/A1_performance.csv) · [Paired differences](results/figures/paired_differences.png) · [Confidence bands](results/statistics/A1_bands.csv)

## Explore the experiments

| Question | Evidence |
|---|---|
| A1–A2 · Does the cause of missingness matter? | [Three mechanisms](results/figures/missing_mechanisms.png) and [mask checks](results/diagnostics/masks/by_record.csv) |
| A3–A4 · What happens with 32 training records? Which cases change direction? | [Training-size heatmap](results/figures/training_size.png) and [paired errors](results/metrics/error_analysis/A4_counts.csv) |
| A5–A6 · Which model ranks better with the same four labels? | [Post-hoc analysis](docs/A5-A6.md) finds a Qwen lead on complete inputs and a deficit at high missingness. |
| A5-S1–S5 · How stable is the crossover? | [Simultaneous bands, random training sets and parameter sensitivity](docs/A5-stability.md) |
| A5-S6 · Additional matched four-record groups | [85 new combinations](docs/A5-S6.md) reproduce the ranking reversal. Its exact location remains uncertain. |
| B1–B3 · Does the direction of transfer matter? | [Cleveland and Hungary, with and without prevalence standardization](results/metrics/distribution_shift/B1_B3_transfer.csv) |
| C1–C3 · How sensitive is Qwen to field names, label mapping and example count? | [Prompt comparisons](results/figures/prompt_ablations.png) and [scores](results/metrics/ablation/C1_C3_prompts.csv) |
| C4 · Post hoc, can combining label mappings reduce errors? | [Symmetrization](docs/C4.md) raised complete four-shot accuracy from 52.91% to 61.10%. At high missingness, more positives were missed. |
| D1–D2 · How do imputation and tree routing affect errors? | [Routing results](results/metrics/sample_efficiency/A3_D1_performance.csv) and [feature contributions](results/metrics/interpretability/D2_mechanisms.csv) |

## Further findings

- **Missingness.** With age always visible and 50% of the other nine fields masked, four-shot AUC fell from 0.6431 under MCAR to 0.5300 under MNAR.
- **Training size.** No primary mean AUC contrast changed sign with training sizes from 32 records to a full fold. A5 separately tests smaller balanced sets.
- **Transfer.** The direction of transfer mattered for the 261 complete Hungarian records. Differences in recording practices may contribute.
- **Prompts.** Removing field names, units and category wording together changed complete-input AUC from 0.7361 to 0.4187 for zero-shot and from 0.7903 to 0.7930 for four-shot.
- **Forest routing.** At 90% missingness, native routing improved AUC but raised the false negative rate from 36.15% to 82.02%.

## Repository layout

| Directory | Contents |
|---|---|
| [src/](src/) | Python modules for data, supervised models, Qwen scoring and analysis |
| [scripts/](scripts/) | Windows launchers and [input checks](scripts/audit/) |
| [config/](config/) | Experiment settings and pinned dependencies |
| [docs/](docs/) | Bilingual methods, reproduction guide and result dictionary |
| [results/](results/) | Predictions, summaries, figures, [audit logs](results/diagnostics/audit/) and run metadata |

## Use the archive

The [results index](results/README.md) links every experiment to the tables, figures and underlying scores. New runs write to the ignored `outputs/` directory. The [reproduction guide](docs/REPRODUCE.md) separates CPU-only analysis of saved predictions from a full Windows/CUDA rerun. The original experiment used BF16 on one RTX 5080 Laptop GPU. Model weights and the source ZIP are downloaded separately.

Use `python -m src.results verify` to check the SHA-256 digests. With the source data and dependencies in place, `python -m src.results replay` restores the predictions in a temporary directory and checks all 23 recomputed tables.

This is a machine learning and pattern recognition course study. Scores are for research and are not calibrated clinical risks. Code is distributed under [AGPL v3](LICENSE). The [UCI Heart Disease dataset](https://doi.org/10.24432/C52P4X) and derived data have separate [attribution and license terms](docs/STUDY.md#data-and-attribution).
