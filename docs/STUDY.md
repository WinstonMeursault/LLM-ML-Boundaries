# How the comparisons were made

[中文版](STUDY.zh-CN.md) · [Overview](../README.md) · [Reproduce the study](REPRODUCE.md) · [Experiment index](../results/README.md) · [C4 post-hoc calibration](C4.md) · [A5–A6](A5-A6.md) · [A5-S1–S5](A5-stability.md)

## Data and attribution

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). [Heart Disease](https://doi.org/10.24432/C52P4X). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit these authors when reusing the data. The dataset license applies to the original data and the record content reproduced in prompts and derived tables. The repository's [AGPL v3](../LICENSE) covers project code. The [Qwen3.5-4B model](https://huggingface.co/Qwen/Qwen3.5-4B) is separately distributed by Qwen.

We used the archive's processed Cleveland and Hungarian files. We retained age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar indicator, resting ECG, maximum heart rate, exercise-induced angina and ST depression. We removed rows missing any of those fields or having nonpositive resting blood pressure or cholesterol. We mapped `num > 0` to the positive class. Categories were decoded for prompts, and values were masked for the experiments. Identifiers are source file names and one-based line numbers.

| Site | Source rows | Retained | Positive | Negative |
|---|---:|---:|---:|---:|
| Cleveland | 303 | 303 | 139 | 164 |
| Hungary | 294 | 261 | 98 | 163 |

Eight of the 33 excluded Hungarian rows were positive. This selection limits external validity. The retained records have no exact matches on all ten features within or between centers. Distinct records do not prove distinct identities. See the [audit](../results/diagnostics/audit/audit_centers.log).

## A. Missing information at prediction time

The outer split is five-fold stratified. Each supervised method selects parameters by mean ROC-AUC in three inner folds, fitting imputation and encoding inside the pipeline. Continuous features use median imputation, categorical features use the mode, and multiclass features use one-hot encoding. LR, SVM, KNN and MLP also standardize continuous features. We evaluated four additional methods alongside logistic regression and random forest, namely histogram gradient boosting, RBF-SVM, KNN and a single-hidden-layer MLP.

Qwen uses the non-thinking chat template. Its score is the next-token logit of the positive label minus that of the negative label. Four demonstrations contain two examples of each class, drawn only from the training fold. Three sets and their reversed orders yield six configurations. Metrics are averaged across configurations, not computed on an ensemble of their predictions. Each severity uses the same split, example order and nested masking order. Repeated predictions on one person are dependent.

- **A1.** Rank rows by an independent random draw per field. Hide the first `round(p × 303)` in each column, using the same order at all severities. Use five draws and a single intact baseline. The 100% point checks identical-input behavior and is excluded from inference.
- **A2.** Keep age visible. Rank the other nine columns by logistic noise plus a standardized dependence score. The score is zero for MCAR, age for MAR, and the field's own value for MNAR. Chest pain uses the indicator for class 4 and resting ECG uses the indicator for a nonzero code. These are simulated dependencies. The [audit](../results/diagnostics/masks/by_record.csv) distinguishes eligible-field fractions from whole-table fractions.
- **A3.** Retrain LR and RF on nested stratified draws of 32, 64 and 128 records, plus the complete fold. Five draws per reduced size share the original test masks. Prompt examples stay fixed.
- **A4.** Pair decisions at 70% and 90% missingness. [Counts](../results/metrics/error_analysis/A4_counts.csv) refer to repeated comparisons. [Cases](../results/metrics/error_analysis/A4_cases.csv) are sampled with fixed seeds.

## B. Center shift

For each fitted fold, give source holdout records a total weight of 1 − α and all target records a total weight of α. Increase α from 0 to 1 in steps of 0.1. Recompute weighted ROC-AUC on the mixture, including cross-center positive-negative pairs. No synthetic missingness is added. B1 transfers from Cleveland to Hungary. B2 reweights classes within each center to match the source training prevalence. B3 reverses direction and retrains. Repeated scoring of the target center does not increase its sample size.

## C and D. Mechanism checks

C1 replaces field names with numbered placeholders and removes units and category wording. C2 switches the system label mapping, example answers and score direction together. C3 compares nested 0/2/4/8-shot examples. D1 holds the forest fixed and switches between imputation and native NaN routing. D2 measures changed leaves and decomposes the LR logit shift into signed contributions from each field. The sum is checked against the model's decision function.

## Interpreting the numbers

Use thresholds of zero for Qwen and SVM margins and 0.5 for probability scores, with ties counted as positive. Bias is the predicted positive fraction minus the observed fraction. Mean drop integrates the difference from baseline over 0–90% and divides by the interval length.

The primary contrast is Qwen ROC-AUC minus LR or RF ROC-AUC. A sign change would trigger a finer grid. None occurred in A1. The [bootstrap](../results/statistics/A1_bootstrap.csv) resamples records within fold and class 5,000 times with shared weights across all comparisons. The 95th percentile of the largest absolute error across 40 contrasts gives the common half-width of 0.06557. This is conditional on the fitted models, masks and examples. The other experiments are exploratory. Historical exposure of the language model to this public dataset cannot be ruled out.
