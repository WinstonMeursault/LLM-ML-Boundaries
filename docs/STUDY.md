# When does Qwen outperform supervised classifiers?

[中文版](STUDY.zh-CN.md) · [Overview](../README.md) · [Reproduction](REPRODUCE.md) · [Results and fields](../results/README.md)

**Main finding.** With full training folds, logistic regression and random forest led in ROC-AUC at every tested missingness level. With four matched labels, Qwen led on complete inputs and trailed under severe missingness. [See the 85 additional matched groups](#s6).

**Contents**

- [1. Research questions and hypotheses](#questions)
- [2. Study design](#design)
  - [2.1 Data, preprocessing and attribution](#data)
  - [2.2 Supervised models and training](#models)
  - [2.3 Qwen3.5-4B and prompting](#prompt)
  - [2.4 Label budgets and pairing](#budget)
  - [2.5 Ranking, decisions and bias](#measures)
  - [2.6 Statistical scope](#inference)
- [3. Missing test fields and training size](#missing)
  - [A1 · Primary random-missingness comparison](#a1)
  - [A2 · Missingness mechanisms](#a2)
  - [A3 · Reducing supervised training size](#a3)
  - [A4 · Paired errors](#a4)
  - [A5 · Crossover with four matched labels](#a5)
    - [Initial study](#initial) · [S1](#s1) · [S2 and S4](#s2) · [S3](#s3) · [S5](#s5) · [S6 extended comparison](#s6)
  - [A6 · How many fields remain, and which ones?](#a6)
- [4. Cross-center distribution shift](#transfer)
  - [B1 · Cleveland → Hungary](#b1)
  - [B2 · Standardizing prevalence](#b2)
  - [B3 · Hungary → Cleveland](#b3)
- [5. Prompt design and label preference](#prompts)
  - [C1 · Field semantics](#c1)
  - [C2 · Label reversal](#c2)
  - [C3 · Demonstration count](#c3)
  - [C4 · Which errors can label symmetrization correct?](#c4)
    - [Methods](#correction) · [Effects](#effects) · [Supervised controls](#supervised)
- [6. How supervised models handle missing fields](#mechanism)
  - [D1 · Imputation and native tree routing](#d1)
  - [D2 · Leaf changes and field contributions](#d2)
- [7. Discussion and limitations](#discussion)
- [8. Conclusion](#conclusion)

<a id="questions"></a>

## 1. Research questions and hypotheses

The course project C2 compares zero-shot and few-shot prompting with supervised classifiers under missingness or distribution shift. We study binary coronary disease classification on UCI Heart Disease, focusing on missing test fields and separately examining cross-center transfer. Experiment C2 below refers specifically to reversing digit labels.

**Primary question.** As test fields disappear, can pretrained Qwen overtake LR or RF trained on a full fold in ROC-AUC? A1 tests this expectation. Two exploratory questions follow. Does the ranking change when both approaches see equally few task labels? Can label mapping reduce decision errors even when ranking changes little?

<a id="design"></a>

## 2. Study design

<a id="data"></a>

### 2.1 Data, preprocessing and attribution

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). [Heart Disease](https://doi.org/10.24432/C52P4X). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit these authors when reusing the data. The dataset license applies to the original data and the record content reproduced in prompts and derived tables. The repository's [AGPL v3](../LICENSE) covers project code. The [Qwen3.5-4B model](https://huggingface.co/Qwen/Qwen3.5-4B) is separately distributed by Qwen.

We used the archive's processed Cleveland and Hungarian files. We retained age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar indicator, resting ECG, maximum heart rate, exercise-induced angina and ST depression. We removed rows missing any of those fields or having nonpositive resting blood pressure or cholesterol. We mapped `num > 0` to the positive class. Categories were decoded for prompts, and values were masked for the experiments. Identifiers are source file names and one-based line numbers.

| Site | Source rows | Retained | Positive | Negative |
|---|---:|---:|---:|---:|
| Cleveland | 303 | 303 | 139 | 164 |
| Hungary | 294 | 261 | 98 | 163 |

Eight of the 33 excluded Hungarian rows were positive. This selection limits external validity. The retained records have no exact matches on all ten features within or between centers. Distinct records do not prove distinct identities. See the [audit](../results/diagnostics/audit/audit_centers.log).

<a id="models"></a>

### 2.2 Supervised models and training

The primary outer split is five-fold stratified. Each supervised method selects parameters by mean ROC-AUC in three inner folds, fitting imputation and encoding inside the pipeline. Continuous features use median imputation, categorical features use the mode, and multiclass features use one-hot encoding. LR, SVM, KNN and MLP also standardize continuous features. We evaluated four additional methods alongside logistic regression and random forest, namely histogram gradient boosting, RBF-SVM, KNN and a single-hidden-layer MLP.

<a id="prompt"></a>

### 2.3 Qwen3.5-4B and prompting

We use full BF16 weights on one RTX 5080 Laptop. The zero-shot prompt specifies the task, missing-value semantics and digit mapping, requesting a single digit. Normally 0 denotes absence and 1 presence. Four-shot inserts four complete records with answers after the same instruction. See the [prompt and scoring code](../src/llm.py).

Qwen uses the non-thinking chat template. Its score is the next-token logit of the positive label minus that of the negative label. Four demonstrations contain two examples of each class, drawn only from the training fold. Three sets and their reversed orders yield six configurations. Metrics are averaged across configurations, not computed on an ensemble of their predictions. Each severity uses the same split, example order and nested masking order. Repeated predictions on one person are dependent.

<a id="budget"></a>

### 2.4 Label budgets and pairing

A1 pairs test inputs across workflows. Supervised models use 242 or 243 training labels per fold and Qwen sees 0 or 4 per prompt. A5 also matches the same four labeled records. This controls task labels while pretraining, computation and learning procedures still differ.

<a id="measures"></a>

### 2.5 Ranking, decisions and bias

ROC-AUC measures the probability of ranking a positive above a negative, with ties worth half. Accuracy depends on the cutoff. FPR measures false alarms among negatives and FNR measures misses among positives.

Use thresholds of zero for Qwen and SVM margins and 0.5 for probability scores, with ties counted as positive. Bias is the predicted positive fraction minus the observed fraction. Mean drop integrates the difference from baseline over 0–90% and divides by the interval length.

<a id="inference"></a>

### 2.6 Statistical scope

The primary contrast is Qwen ROC-AUC minus LR or RF ROC-AUC. A sign change would trigger a finer grid. None occurred in A1. The [bootstrap](../results/statistics/A1_bootstrap.csv) resamples records within fold and class 5,000 times with shared weights across all comparisons. The 95th percentile of the largest absolute error across 40 contrasts gives the common half-width of 0.06557. This is conditional on the fitted models, masks and examples. The other experiments are exploratory. Historical exposure of the language model to this public dataset cannot be ruled out.

<a id="missing"></a>

## 3. Missing test fields and training size

<a id="a1"></a>

### A1 · Primary random-missingness comparison

Rank rows by an independent random draw per field. Hide the first `round(p × 303)` in each column, using the same order at all severities. Use five draws and a single intact baseline. The 100% point checks identical-input behavior and is excluded from inference.

Mean ROC-AUC when all ten fields are eligible for masking. None of the four contrasts changed sign across the ten levels from 0% to 90%. All 40 simultaneous upper bounds were below zero. [Eight methods](../results/metrics/missingness/A1_performance.csv) · [Bands](../results/statistics/A1_bands.csv)

| Method | Complete | 50% missing | 90% missing |
|---|---:|---:|---:|
| LR | 0.8802 | 0.7736 | 0.6277 |
| RF | 0.8691 | 0.7687 | 0.6241 |
| Qwen 0-shot | 0.7361 | 0.5881 | 0.4746 |
| Qwen 4-shot | 0.7903 | 0.6373 | 0.4823 |

![A1 paired differences and simultaneous bands](../results/figures/paired_differences.png)

<a id="a2"></a>

### A2 · Missingness mechanisms

Keep age visible. Rank the other nine columns by logistic noise plus a standardized dependence score. The score is zero for MCAR, age for MAR, and the field's own value for MNAR. Chest pain uses the indicator for class 4 and resting ECG uses the indicator for a nonzero code. These are simulated dependencies. The [audit](../results/diagnostics/masks/by_record.csv) distinguishes eligible-field fractions from whole-table fractions.

At 50% missingness across nine eligible fields, four-shot AUC was 0.6431 under MCAR, 0.5910 under MAR and 0.5300 under MNAR. FNR rose from 30.49% under MCAR to 50.52% under MNAR. A1 uses ten eligible fields. [Mechanism results](../results/metrics/missingness/A2_mechanisms.csv)

![Three simulated mechanisms](../results/figures/missing_mechanisms.png)

<a id="a3"></a>

### A3 · Reducing supervised training size

Retrain LR and RF on nested stratified draws of 32, 64 and 128 records, plus the complete fold. Five draws per reduced size share the original test masks. Prompt examples stay fixed.

With 32 labels and complete inputs, LR and RF still reached 0.8299 and 0.8391 against 0.7903 for four-shot. No primary mean contrast changed sign at these training sizes. [Training sizes](../results/metrics/sample_efficiency/A3_D1_performance.csv)

<a id="a4"></a>

### A4 · Paired errors

Pair decisions at 70% and 90% missingness. [Counts](../results/metrics/error_analysis/A4_counts.csv) refer to repeated comparisons. [Cases](../results/metrics/error_analysis/A4_cases.csv) are sampled with fixed seeds.

Among positive records at 90% missingness, LR detected a case missed by four-shot in 2,800 paired decisions. The reverse occurred 25 times. Each record contributes multiple masks and prompt configurations.

<a id="a5"></a>

### A5 · Crossover with four matched labels

A3 stopped at 32 labels. A5 reduces the budget further. The initial study and S1–S5 use 15 fold-group combinations. S6 adds 85. Jump to the [expanded comparison](#s6) for the latest estimates.

<a id="initial"></a>

#### Initial study · 15 matched groups

Mean Cleveland ROC-AUC across five folds. Within each budget the Qwen demonstrations and supervised training records are identical. Eight-shot predictions cover four missingness levels.

| Missing | 4-shot | LR 4 | RF 4 | 8-shot | LR 8 | RF 8 |
|---|---|---|---|---|---|---|
| 0% | 0.7903 | 0.5942 | 0.7189 | 0.7797 | 0.7145 | 0.7761 |
| 30% | 0.7006 | 0.5847 | 0.6565 | 0.7037 | 0.6684 | 0.6977 |
| 60% | 0.6143 | 0.5756 | 0.6161 | 0.6198 | 0.6302 | 0.6501 |
| 90% | 0.4823 | 0.5526 | 0.5522 | 0.4903 | 0.5718 | 0.5652 |

![Four matched records, Qwen minus supervised AUC and pointwise intervals](../results/figures/limits/matched.png)

- **Same four records.** On complete inputs the Qwen differences versus LR and RF are +0.1961 [0.1446, 0.2475] and +0.0714 [0.0260, 0.1171]. At 90% they are −0.0703 [−0.1017, −0.0382] and −0.0699 [−0.1019, −0.0367]. Mean differences change sign between 50% and 60% for RF and between 70% and 80% for LR. Nearby intervals include zero, so the exact crossover is uncertain.
- **Variation across groups.** All three example group indices show this direction at both endpoints after averaging across folds. On complete inputs Qwen beats LR in 13 and RF in 9 of the 15 fold-group combinations. Its 52.91% accuracy trails LR at 55.35% and RF at 64.11%. Better ranking does not guarantee better decisions at the default threshold.
- **Same eight records.** On complete inputs the eight-shot lead over RF is inconclusive at 0.0036 [−0.0403, 0.0478].
- **Fixed 4-shot.** On complete inputs RF overtakes Qwen between 8 and 12 training records and LR between 16 and 24. Only the supervised models receive more labels here. A5 uses balanced samples and fixed parameters, so the 32-record estimates should stay separate from A3.

![Supervised training sizes against fixed prompts](../results/figures/limits/A5.png)

**Methods.** Reuse five A1 folds and three demonstration sets per fold. The first four and eight records have equal class counts. Extend each set without replacement from its remaining training fold to 12, 16, 24 and 32 records, keeping classes balanced. The seed sequence contains 20261218, fold and group. Sort training IDs and fit the original preprocessing inside each subset. Fix LR alpha=1 and RF at 500 trees, minimum leaf size 1 and seed 1861866216. Four records cannot support the original three-fold tuning. Qwen uses the normal mapping with metrics computed separately for forward and reverse demonstration order. Matching task labels leaves differences in pretraining, hyperparameters and computing cost.

Average metrics equally across folds, example sets and mask repetitions. Reuse the 5,000 shared C4 patient draws stratified by fold and class. Shading shows pointwise 95% percentile intervals for Qwen minus the supervised model. These hold subsets, fits and masks fixed, omit training sample variability and have no multiplicity adjustment. The 100% condition is diagnostic only.

[Training sequences](../results/metadata/limits/A5_subsets.csv) · [Scores](../results/predictions/limits/A5_scores.csv) · [Cell metrics](../results/metrics/limits/A5_detail.csv) · [Matched four](../results/metrics/limits/A5_matched.csv) · [Summary](../results/metrics/limits/A5_summary.csv) · [Intervals](../results/statistics/limits/A5_intervals.csv) · [Resampled differences](../results/statistics/limits/A5_deltas.npz)

<a id="checks"></a>

#### S1–S5 · Stability of the initial results

<a id="s1"></a>

##### S1 · Does one group or order drive the result?

Within each outer fold, compute metrics for three balanced four-record sets and both demonstration orders. Average orders, mask repetitions and folds equally. The table summarizes 15 fold-group combinations. The last two columns show the range of mean differences after dropping one combination or an entire fold.

| Comparator | Missing | Wins | Median difference | Drop one group | Drop one fold |
|---|---|---|---|---|---|
| LR | 0% | 13/15 | +0.1926 | +0.1780 to +0.2117 | +0.1757 to +0.2173 |
| RF | 0% | 9/15 | +0.0441 | +0.0506 to +0.0801 | +0.0477 to +0.0917 |
| LR | 90% | 2/15 | −0.0545 | −0.0767 to −0.0609 | −0.0868 to −0.0494 |
| RF | 90% | 4/15 | −0.0547 | −0.0758 to −0.0594 | −0.0851 to −0.0540 |

Against RF the forward and reverse mean differences are 0.0764 and 0.0665 on complete inputs and −0.0668 and −0.0729 at 90%. Endpoint directions survive these checks, though individual groups vary considerably. The groups share test records and the 60 example slots cover 51 distinct patients. An independent binomial test would be inappropriate.

[Order details](../results/metrics/stability/S1_orders.csv) · [Distribution and win counts](../results/metrics/stability/S1_summary.csv) · [Exclusions](../results/metrics/stability/S1_exclusions.csv). A group of −1 drops the entire fold.

<a id="s2"></a>
<a id="s4"></a>

##### S2 and S4 · Can we locate the crossover?

![Simultaneous bands and differences by budget and missingness](../results/figures/stability/bands.png)

The top panels show approximate simultaneous 95% bands for 20 comparisons spanning two models and ten levels with four matched records. For each of the 5,000 paired A5 patient draws, take the largest absolute deviation from the point estimates across comparisons. The 95th percentile of these maxima gives a common half-width of 0.05850. These ranges refer to the grid in steps of 10 percentage points.

| Comparator | Above zero | Includes zero | Below zero |
|---|---|---|---|
| LR | 0%–50% | 60%–80% | 90% |
| RF | 0%–20% | 30%–80% | 90% |

The LR lower bound at 50% is just 0.0006. The bottom panels expand to 120 contrasts across six training sizes, increasing the half-width to 0.06340. Stars mark intervals excluding zero. Red favors Qwen and blue favors the supervised comparator. Only the first row matches label counts. Intervals condition on training sets, prompts and masks and omit uncertainty from new demonstrations or post-hoc selection of the research question.

| Comparator | Complete minus 90% contrast | Pointwise 95% interval | Most frequent first switch | Multiple switches | No switch |
|---|---:|---|---|---:|---:|
| LR | 0.2664 | [0.2087, 0.3222] | 70%–80% (61.64%) | 1 | 0 |
| RF | 0.1413 | [0.0882, 0.1937] | 60%–70% (32.26%) | 131 | 2 |

Subtracting within each draw retains endpoint dependence. Scan increasing rates, skipping exact zero differences, and record the first sign change bracket and total switches. The RF mean crosses between 50% and 60%, yet only 18.76% of draws first switch there. Direction is more stable than location. Frequencies include curves without switches in the denominator and do not give probabilities for a true threshold.

[Bands](../results/statistics/stability/S2_bands.csv) · [Maxima](../results/statistics/stability/S2_maxima.csv) · [Endpoint changes](../results/statistics/stability/S4_interaction.csv) · [Draws](../results/statistics/stability/S4_draws.csv) · [First switch](../results/statistics/stability/S4_first.csv). A −1 denotes no switch.

<a id="s3"></a>

##### S3 · New supervised training sets

In each fold, sample 500, 500, 200, 200, 100 and 100 balanced sets for 4, 8, 12, 16, 24 and 32 records respectively, totaling 8,000 sets. Sample without replacement inside each set, allowing overlap across sets. Sizes within a draw are nested. Seeds combine 2026121805, fold and draw index. Use A5 preprocessing and defaults. Compute AUC within folds and mask repetitions before equal averaging.

To match the three sets per fold in A5, resample three of the fitted sets per fold with replacement and average across folds, repeating 5,000 times with seed components 20261218 and training size. The upper panels shade the middle 95% of these training-set averages. Both Qwen and test patients stay fixed. These ranges address different variation from S2 patient resampling and cannot simply be combined.

![Random subsets and fixed hyperparameter sensitivity](../results/figures/stability/sensitivity.png)

| Four labels | Missing | A5 | Random triple mean | Middle 95% | Below A5 | Below fixed Qwen |
|---|---|---|---|---|---|---|
| LR | 0% | 0.5942 | 0.6724 | [0.5928, 0.7420] | 2.84% | 100% |
| RF | 0% | 0.7189 | 0.7230 | [0.6565, 0.7817] | 43.38% | 99.06% |
| LR | 90% | 0.5526 | 0.5588 | [0.5320, 0.5833] | 31.30% | 0% |
| RF | 90% | 0.5522 | 0.5537 | [0.5301, 0.5754] | 45.04% | 0% |

**The original complete-input LR estimate sits near the lower tail.** Its paired gap of 0.1961 is sensitive to training record selection. Subtracting random triple means from fixed Qwen reduces the complete-input LR gap to 0.1179 and gives 0.0673 for RF. Both still beat Qwen at 90%. Using just one set per fold gives 99.20% and 89.60% below fixed Qwen on complete inputs. These conditional frequencies cannot substitute for a matched experiment changing both methods' labeled records. S6 changes the training records for both sides.

In the [sampling summary](../results/metrics/stability/S3_summary.csv), single uses one set per fold and triples uses three. Below columns use strict inequalities.

<a id="s5"></a>

##### S5 · Do supervised model settings change the findings?

Reuse all 15 original A5 sequences at six training sizes. Vary LR alpha over 0.01, 0.1, 1, 10 and 100. RF uses 500 trees, minimum leaf size 1 and eight combinations of candidate features (square root or all), bootstrap (on or off) and depth (unlimited or 2). The defaults are LR index 2 and RF index 0. This adds 1,170 fits. The lower panels show all settings for four records. We did not select a new model on the test data.

With four records and complete inputs, LR ranges from 0.5753 to 0.6121 and RF from 0.6696 to 0.7228, below Qwen at 0.7903. At 90% LR ranges from 0.5526 to 0.5540 and RF from 0.5328 to 0.5546, above Qwen at 0.4823. All 13 settings retain the endpoint reversal. Turning off bootstrap alone changes complete-input RF AUC from 0.7189 to 0.7221. In the [full grid](../results/metrics/stability/S5_summary.csv), delta is fixed 4-shot minus the specified configuration.

<a id="s6"></a>

#### S6 · 85 additional matched groups

The primary analysis uses 85 additional fold-group combinations. Each of five Cleveland folds adds 17 balanced four-record sets shared by all methods. Qwen ranks higher on complete inputs and lower at 80% and 90% missingness. Intermediate differences are uncertain. The same 303 records, folds and masks make this a post-hoc robustness check.

![Ranking, accuracy and intervals for additional groups](../results/figures/s6/s6.png)

##### Sensitivity to training records

From the original 15 to the new 85, complete-input AUC moves from 0.5942 to 0.6768 for LR, 0.7189 to 0.7271 for RF and 0.7903 to 0.7852 for Qwen. LR approaches the S3 random triple mean of 0.6724. The Qwen lead over LR shrinks from 0.1961 to 0.1084.

| Missing | New Qwen | New LR | New RF | All Qwen | All LR | All RF |
|---|---|---|---|---|---|---|
| 0% | 0.7852 | 0.6768 | 0.7271 | 0.7860 | 0.6644 | 0.7258 |
| 30% | 0.7033 | 0.6504 | 0.6698 | 0.7029 | 0.6405 | 0.6678 |
| 50% | 0.6404 | 0.6252 | 0.6346 | 0.6399 | 0.6181 | 0.6339 |
| 60% | 0.6171 | 0.6187 | 0.6249 | 0.6167 | 0.6122 | 0.6236 |
| 70% | 0.5739 | 0.6036 | 0.6058 | 0.5736 | 0.5980 | 0.6036 |
| 80% | 0.5239 | 0.5877 | 0.5879 | 0.5236 | 0.5840 | 0.5856 |
| 90% | 0.4834 | 0.5569 | 0.5522 | 0.4832 | 0.5562 | 0.5522 |

Both new mean gaps switch between 50% and 60%. Pooling 100 groups moves the LR switch to 60%–70% and leaves RF at 50%–60%. Only 29.92% and 29.10% of new bootstrap curves first switch at 50%–60% against LR and RF. A precise threshold is unsupported. The original A5 used a denser grid.

##### Stability of the differences

The complete-to-90% decline in the lead is 0.1819 [0.1283, 0.2365] against LR and 0.1270 [0.0764, 0.1768] against RF, using pointwise 95% intervals. Both endpoints exclude zero across 14 contrasts, though the complete-input RF lower bound is only +0.0019. Individual groups go from ahead to behind in 54/85 and 46/85 cases.

| Comparator | Missing | Qwen minus comparator AUC | Approximate simultaneous 95% interval |
|---|---|---:|---|
| LR | 0% | +0.1084 | [0.0522, 0.1646] |
| RF | 0% | +0.0581 | [0.0019, 0.1143] |
| LR | 90% | −0.0735 | [−0.1297, −0.0173] |
| RF | 90% | −0.0688 | [−0.1250, −0.0126] |

At the default cutoff, complete-input accuracy is 54.43% for Qwen versus 62.55% for LR and 66.30% for RF. Qwen FPR is 80.46%. At 90%, Qwen accuracy reaches 55.67% versus 54.01% and 52.94%, but FNR reaches 86.51% and positive F1 is 0.214. S6 does not establish the cause of this discrepancy.

##### Resampling method

Average metrics equally over folds, groups, mask repetitions and orders after separate evaluation. Cross 5,000 C4 patient draws stratified by fold and label with within-fold resampling of entire demonstration sets with replacement at their original counts (seed 20261222). Share weights across methods, rates and orders. Each cohort uses its own approximate simultaneous band based on the 95th percentile of the maximum absolute deviation. Fixed folds and masks exclude uncertainty from new centers and resplitting. Dependence due to overlapping training records is only partially represented.

[Endpoint changes](../results/statistics/s6/endpoints.csv) · [First switches](../results/statistics/s6/first_switch.csv) · [Draw details](../results/statistics/s6/switches.csv) · [Differences and group weights](../results/statistics/s6/bootstrap.npz) · [Cell metrics](../results/metrics/s6/detail.csv)

[Metrics](../results/metrics/s6/summary.csv) · [Intervals](../results/statistics/s6/intervals.csv) · [Paired differences](../results/metrics/s6/paired.csv)

<a id="a6"></a>

### A6 · How many fields remain, and which ones?

This post-hoc breakdown uses the corrected scores defined in [C4](#c4).

A6 reuses full-fold A1 LR and RF alongside raw zero-shot and four-shot predictions and C4 symmetric scores. At 90% missingness, 540 of 1,515 record-mask combinations have no visible fields, 572 have one, 298 have two and 105 have at least three. All blank AUCs are 0.5. With one visible field, four-shot AUC is 0.4878 before and 0.4883 after correction, versus 0.6261 for LR and 0.6287 for RF.

![Visible field count and single-field AUC across shared levels](../results/figures/limits/A6.png)

The figure uses the shared 0%, 30%, 60% and 90% levels. The table uses all levels from 0% to 90% for records with exactly one visible field.

| Only visible field | Patients | 4-shot | LR | RF |
|---|---:|---:|---:|---:|
| Chest pain type cp | 68 | 0.2844 | 0.7442 | 0.7730 |
| Maximum heart rate thalach | 74 | 0.3241 | 0.7380 | 0.7197 |
| ST depression oldpeak | 73 | 0.7139 | 0.7153 | 0.7458 |

Qwen tends to rank in the opposite direction with chest pain type or maximum heart rate alone. ST depression retains discriminatory value. Patient subsets differ by field, with few observations per fold. These descriptive results cannot establish misunderstanding or causal contributions to the overall gap. Overall AUC also includes cross-stratum pairs, so a weighted average of strata cannot recover it.

**Aggregation.** The all panel spans 0% through 90%, paired uses the four shared levels and r90 isolates 90%, with count 3 denoting three or more. Within each stratum deduplicate patient-mask pairs and split each patient's weight equally across their distinct masks. Compute metrics within fold and configuration before equal averaging. Single-class cells have undefined AUC. The summary counts valid cells. This affects resting blood pressure in paired and r90. A6 has no significance tests.

[Masks and fields](../results/metadata/limits/A6_masks.csv) · [Coverage](../results/metrics/limits/A6_coverage.csv) · [Details](../results/metrics/limits/A6_detail.csv) · [Summary](../results/metrics/limits/A6_summary.csv)

<a id="transfer"></a>

## 4. Cross-center distribution shift

For each fitted fold, give source holdout records a total weight of 1 − α and all target records a total weight of α. Increase α from 0 to 1 in steps of 0.1. Recompute weighted ROC-AUC on the mixture, including cross-center positive-negative pairs. No synthetic missingness is added.

<a id="b1"></a>

### B1 · Cleveland → Hungary

With Cleveland as source, increasing the target share from 0% to 100% raised four-shot AUC from 0.7903 to 0.7996. LR fell from 0.8802 to 0.8710 and RF rose from 0.8691 to 0.8759. Transfer did not uniformly degrade ranking.

<a id="b2"></a>

### B2 · Standardizing prevalence

Weight each class within each center to match source training prevalence. With only Hungarian test records, four-shot accuracy changed from 55.59% to 59.94% while AUC stayed at 0.7996. Class weights change the contribution to accuracy but preserve relative positive-negative pair weights within a single center.

<a id="b3"></a>

### B3 · Hungary → Cleveland

Reversing direction and retraining in Hungary reduced four-shot AUC from 0.8043 to 0.7849, LR from 0.8762 to 0.8477 and RF from 0.8872 to 0.8566. Repeated scoring of target records across folds does not add independent observations. [Both directions](../results/metrics/distribution_shift/B1_B3_transfer.csv)

![Random masking and transfer in both directions](../results/figures/missingness_and_transfer.png)

<a id="prompts"></a>

## 5. Prompt design and label preference

We vary field descriptions, label mappings and demonstration counts using the same model and task records. [Ablation results](../results/metrics/ablation/C1_C3_prompts.csv)

<a id="c1"></a>

### C1 · Field semantics

Replacing names with numbers while removing units and category wording changed complete-input zero-shot AUC from 0.7361 to 0.4187 and four-shot AUC from 0.7903 to 0.7930. Demonstrations may supply mapping cues. The joint ablation cannot isolate the effect of field names.

<a id="c2"></a>

### C2 · Label reversal

Reverse the instructions, example answers and score direction together to compare positive-oriented scores. On complete inputs, zero-shot and four-shot decisions flipped 91.43% and 89.39% of the time. AUC changed from 0.7361 to 0.7344 and from 0.7903 to 0.5614 respectively. Zero-shot rankings changed little even as many decisions crossed zero.

<a id="c3"></a>

### C3 · Demonstration count

Using nested sets with 0, 2, 4 and 8 examples yielded complete-input AUCs of 0.7361, 0.7719, 0.7903 and 0.7797. Eight examples offered no further gain.

![Prompt ablations](../results/figures/prompt_ablations.png)

<a id="c4"></a>

### C4 · Which errors can label symmetrization correct?

**Post-hoc exploration.** The high flip rates in C2 motivated combining mappings without changing model weights. C4 uses original A1 and C2 predictions and excludes the new S6 demonstration groups.

<a id="correction"></a>

#### C4-0 to C4-2 · Scores, decomposition and controls

Read raw digit logits from each table. Let N = z1 − z0 and dR = z1_R − z0_R. The reversed positive digit is 0, so R = −dR. Except for J, applying sigmoid to each score yields a probability normalized over digits 0 and 1 only. It cannot directly quantify clinical risk.

| ID and column | Method | Coverage |
|---|---|---|
| C4-0N / N and C4-0R / R | Normal and oriented reversed scores | All levels for N, five for R |
| C4-1 / C | Subtract blank N for the same fold, prompt, examples and order | 0% through 100% in steps of 10% |
| C4-2L / L | (N − dR)/2 = (N + R)/2 | 0, 30, 60, 90, 100% |
| C4-2P / P | Logit of the mean of sigmoid(N) and sigmoid(R) | Same as L |
| C4-3 / J and C4-4 / S | Supervised threshold and positive-slope Platt scaling, summarized separately | All levels |

**Interpretation.** Every pair satisfies b = (N + dR)/2, N = L + b and dR = −L + b. Swapping mappings changes the sign of L and preserves b. This identity cannot identify the mechanisms behind semantics and digit preference. On complete inputs b alone has mean within-cell AUC of 0.7103 and 0.7744. Four-shot mean b drops from 1.290 on complete inputs to −0.286 at 90%. The mapping may interact with inputs, examples and task interpretation. Averaging two predictions may also reduce noise. Deployment would require two prompts, roughly twice the scoring calls of one mapping.

![Raw digit margins and shared component distributions](../results/figures/calibration/components.png)

Dashed lines mark L = 0 and dotted lines b = 0. Box plots pool repeated observations and hide outliers. See [distributions, class means, oriented rank correlation and agreement](../results/metrics/calibration/components.csv) and [breakdown by visible field count](../results/metrics/calibration/visible.csv). Constant scores have undefined rank correlation. Visible counts are descriptive because field identity and missingness patterns can also change.

**Two simple controls.** Subtracting a constant within a cell preserves every positive-negative ordering and tie, hence AUC. Blank offsets were −3.25 for zero-shot and −4.875 to −2.375 for four-shot. The prompt still contains the instructions, ten unknown values and any demonstrations. Subtracting this negative offset classified every complete input as positive. L subtracts a different b per observation and can change ranks. By monotonicity and sigmoid(−x) = 1 − sigmoid(x), the probability for P reaches 0.5 exactly when N + R reaches zero. P and L agree on every hard decision, yet complete zero-shot AUC is 0.7679 for P and 0.7574 for L.

**Ties and probabilities.** As in A1, ties count as positive. At 100% all C scores tie. Positive, negative and random tie breaking give expected accuracies of 45.87%, 54.13% and 50%. In the [detail table](../results/metrics/calibration/detail.csv), strict and half denote a strict positive margin and equal allocation. The balanced column gives balanced accuracy, F1 uses the positive class and flip_rate compares with N. Brier is mean squared probability error. NLL uses natural logs. ECE weights absolute gaps by bin frequency in five equal-width positive probability bins. The ece_rank sensitivity uses five midrank bins to keep ties together. With about 60 observations per fold and 20 per subfold, sparse bins can fluctuate greatly. Favor Brier and NLL.

![Reliability and decision scores near zero](../results/figures/calibration/reliability.png)

Larger markers indicate more observations. These descriptive plots pool prediction rows. The reported ECE averages within-cell estimates and cannot be reconstructed from the pooled curves. [Bin records](../results/metrics/calibration/bins.csv)

<a id="effects"></a>

#### Effects and failure conditions

Normal mapping N → symmetric logits L. Accuracy is in percent. Bias is the predicted positive fraction minus the observed fraction in percentage points (pp). The 100% condition is diagnostic only. [All metrics](../results/metrics/calibration/summary.csv) · [Paired differences and intervals](../results/statistics/calibration/intervals.csv)

| Shots | Missing | ROC-AUC | Accuracy | Positive rate bias | Brier |
|---|---|---|---|---|---|
| 0 | 0% | 0.7361 → 0.7574 | 50.49 → 59.08 | +45.55 → +30.38 | 0.3132 → 0.2260 |
| 0 | 30% | 0.6456 → 0.6568 | 51.63 → 60.53 | +33.60 → +11.36 | 0.2953 → 0.2344 |
| 0 | 60% | 0.5786 → 0.5833 | 54.67 → 59.67 | +7.85 → -10.89 | 0.2853 → 0.2497 |
| 0 | 90% | 0.4746 → 0.4736 | 53.36 → 55.38 | -29.64 → -37.63 | 0.3675 → 0.3339 |
| 0 | 100% | 0.5000 → 0.5000 | 54.13 → 54.13 | -45.87 → -45.87 | 0.4259 → 0.3879 |
| 4 | 0% | 0.7903 → 0.7896 | 52.91 → 61.10 | +43.80 → +29.44 | 0.3104 → 0.2223 |
| 4 | 30% | 0.7006 → 0.7000 | 55.57 → 63.04 | +30.75 → +12.34 | 0.2926 → 0.2297 |
| 4 | 60% | 0.6143 → 0.6120 | 58.22 → 61.28 | +3.57 → -12.73 | 0.2859 → 0.2570 |
| 4 | 90% | 0.4823 → 0.4818 | 55.31 → 56.24 | -34.32 → -38.66 | 0.3809 → 0.3605 |
| 4 | 100% | 0.5000 → 0.5000 | 54.13 → 54.13 | -45.87 → -45.87 | 0.4358 → 0.4112 |

![Accuracy, AUC, bias and both error rates by prompt](../results/figures/calibration/decisions.png)

- **Complete inputs.** Zero-shot AUC changed by +0.0213 with a pointwise 95% interval of [0.0104, 0.0331]. Four-shot AUC changed by −0.0007 [−0.0101, 0.0087], yet accuracy rose by 8.20 pp [6.31, 10.12]. Four-shot FPR fell from 83.96% to 63.14% while FNR rose from 3.57% to 10.29%. Fewer false positives accounted for most of the gain with little change in ranking.
- **Bias depends on missingness.** Four-shot absolute mean bias decreased by 18.41 pp [15.87, 19.90] at 30% and increased by 9.16 pp [3.40, 14.88] at 60%. Taking absolute values before averaging gives the same directions. The grid cannot locate a precise transition. The zero-shot interval for the change in absolute mean bias at 60% includes zero.
- **90% missing.** Four-shot accuracy still rose by 0.93 pp while FNR rose from 86.12% to 89.85%. Of 1,515 record-mask combinations, 540 had no visible fields. Both prompts had near-chance AUC. Lower probability losses do not demonstrate recovery of missing information.

<a id="supervised"></a>

#### C4-3 and C4-4 · Supervised controls and statistical scope

Within each original test fold, stratify into three parts, keeping each record together across configurations and masks. Rotate the held-out part. Fit on about 40 complete records from the other two parts, then apply the same parameters at all levels. Demonstrations come from the original training fold. J maximizes TPR − FPR over unique scores and the next float above the maximum. Break ties by proximity to zero and then the higher threshold. J only supplies decisions and ranking. S minimizes summed NLL plus half the squared slope, with slope at least 0.000001 and unpenalized intercept. Both preserve AUC within each subfold.

The [supervised table](../results/metrics/calibration/supervised_summary.csv) averages subfold metrics equally. On complete four-shot inputs the matched N, J and S accuracies are 52.88%, 70.42% and 71.80%. At 90% the Brier score rises from 0.3807 for N to 0.4033 for S. These comparisons use extra labels and provide no independent external validation.

<a id="mechanism"></a>

## 6. How supervised models handle missing fields

<a id="d1"></a>

### D1 · Imputation and native tree routing

Hold the forest fixed and change how missing test values are handled. At 90% missingness, switching from imputation to native NaN routing raised AUC from 0.6241 to 0.6493 and lowered FPR from 49.71% to 4.89%, while FNR rose from 36.15% to 82.02%. [Routing comparison](../results/metrics/sample_efficiency/A3_D1_performance.csv)

<a id="d2"></a>

### D2 · Leaf changes and field contributions

Compare each tree’s leaf before and after masking. At 90% missingness, about 79.35% of trees changed leaves with imputation and 75.54% with native routing. For LR, sum signed field contributions to the log-odds change and check against the decision function. This accounts for changes to model scores without identifying causes of disease. [Mechanism details](../results/metrics/interpretability/D2_mechanisms.csv)

<a id="discussion"></a>

## 7. Discussion and limitations

**The result depends on both labels and visible fields.** In A1 and A3, supervised methods retained a ranking advantage even with 32 records. A5 found a Qwen lead on complete inputs when both sides saw the same four records. A6 suggests that Qwen uses some isolated fields better than others. This pattern is compatible with a benefit from pretraining, but the design does not isolate that contribution.

**Ranking and decisions can favor different methods.** In the new S6 groups Qwen had higher AUC and lower accuracy on complete inputs. At 90% missingness both rankings reversed. C4 shows how score adjustments can trade fewer false positives for more missed cases. D1 reveals a similar trade-off for RF. Accuracy alone obscures this change.

**Scope.** The study covers one public dataset, two centers and one language model. Complete-case selection affects transfer and synthetic masks cannot cover every real missingness process. S6 adds demonstration sets without adding patients. The estimated crossover depends on the grid and sampling and has no clinical cutoff interpretation.

<a id="conclusion"></a>

## 8. Conclusion

A1 found no AUC crossover in favor of Qwen on its tested grid. With four matched labels, the direction reversed as fields disappeared. Qwen led on complete inputs and trailed under severe missingness. New S6 groups placed the mean crossing between 50% and 60%, with stronger evidence for the change in direction than for its exact location.
