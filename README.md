# LLM-ML-Boundaries

[中文说明](docs/README.zh-CN.md) · [Study design](docs/STUDY.md) · [Reproduction](docs/REPRODUCE.md) · [Prediction files](results/)

**When clinical fields disappear, does a prompted language model overtake a classifier trained on the same task?** On the Cleveland subset of UCI Heart Disease, neither zero-shot nor four-shot Qwen3.5-4B overtook logistic regression or random forest in ROC-AUC at any of the ten tested missingness levels.

The most surprising result was a disagreement between metrics. With four examples, Qwen's accuracy rose from **52.9% to 55.3%** as missingness increased from 0% to 90%. Over the same range, its false negative rate rose from **3.6% to 86.1%**. The model switched from overpredicting positive cases to missing most of them.

![ROC-AUC and prediction bias across missingness and two transfer directions](results/stages123/complete/overview.png)

## Main comparison

Five-fold out-of-fold predictions on 303 Cleveland records. Training records and demonstrations stay complete. Each test record loses fields under nested random masks. The numbers are mean ROC-AUC across folds, mask repetitions and applicable prompt configurations.

| Method | Complete | 50% missing | 90% missing |
|---|---:|---:|---:|
| Logistic regression | 0.8802 | 0.7736 | 0.6277 |
| Random forest | 0.8691 | 0.7687 | 0.6241 |
| Qwen3.5-4B · zero-shot | 0.7361 | 0.5881 | 0.4746 |
| Qwen3.5-4B · four-shot | 0.7903 | 0.6373 | 0.4823 |

All 40 upper bounds for Qwen minus baseline were below zero under the study's approximate 95% simultaneous bands. The paired bootstrap holds fitted models, masks and demonstrations fixed. The comparison concerns these particular workflows, with different amounts of labeled data. It does not establish a general ranking of model families.

[All eight classifiers](results/stages123/complete/a1.csv) · [Paired differences](results/stages123/complete/differences.png) · [Confidence bands](results/stages123/complete/bands.csv)

## Explore the experiments

| Question | Evidence |
|---|---|
| A1–A2 · Does the cause of missingness matter? | [Three mechanisms](results/a2/complete/overview.png) and [mask checks](results/a2/mask_audit.csv) |
| A3–A4 · What happens with 32 training records? Which cases change direction? | [Training-size heatmap](results/extensions/summary/training.png) and [paired errors](results/extensions/summary/a4_counts.csv) |
| B1–B3 · Does the direction of transfer matter? | [Cleveland and Hungary, with and without prevalence standardization](results/stages123/complete/shift.csv) |
| C1–C3 · How sensitive is Qwen to field names, label mapping and example count? | [Prompt comparisons](results/extensions/summary/prompts.png) and [scores](results/extensions/summary/prompts.csv) |
| D1–D2 · How do imputation and tree routing affect errors? | [Routing results](results/extensions/summary/a3_d1.csv) and [feature contributions](results/extensions/summary/d2.csv) |

## Repository layout

| Directory | Contents |
|---|---|
| [src/](src/) | Python modules for data, supervised models, Qwen scoring and analysis |
| [scripts/](scripts/) | Windows launchers and [input checks](scripts/audit/) |
| [config/](config/) | Experiment settings and pinned dependencies |
| [docs/](docs/) | Chinese overview, methods, reproduction guide and result dictionary |
| [results/](results/) | Predictions, summaries, figures, [audit logs](results/audit/) and frozen run snapshots |

## Use the archive

The tables, figures, fold assignments and per-record scores are available directly in this repository. The [reproduction guide](docs/REPRODUCE.md) separates CPU-only analysis of saved predictions from a full Windows/CUDA rerun. The original experiment used BF16 on one RTX 5080 Laptop GPU. Model weights and the source ZIP are downloaded separately.

This is a machine learning and pattern recognition course study. Scores are for research and are not calibrated clinical risks. Code is distributed under [AGPL v3](LICENSE). The [UCI Heart Disease dataset](https://doi.org/10.24432/C52P4X) and derived data have separate [attribution and license terms](docs/STUDY.md#data-and-attribution).
