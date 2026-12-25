# A5-S1 to S5 · How stable is the crossover with four labels?

[中文版](A5-stability.zh-CN.md) · [A5 and A6](A5-A6.md) · [Results index](../results/README.md) · [A5-S6](A5-S6.md)

This exploratory analysis follows the observed A5 crossover on 303 Cleveland records. The primary contrast is normal-mapping Qwen 4-shot ROC-AUC minus LR or RF ROC-AUC. A positive value favors Qwen's ranking. We reuse five folds, masks and prompts without updating Qwen. The 100% blank condition is a consistency check only.

## S1 · Does one group or order drive the result?

Within each outer fold, compute metrics for three balanced four-record sets and both demonstration orders. Average orders, mask repetitions and folds equally. The table summarizes 15 fold-group combinations. The last two columns show the range of mean differences after dropping one combination or an entire fold.

| Comparator | Missing | Wins | Median difference | Drop one group | Drop one fold |
|---|---|---|---|---|---|
| LR | 0% | 13/15 | +0.1926 | +0.1780 to +0.2117 | +0.1757 to +0.2173 |
| RF | 0% | 9/15 | +0.0441 | +0.0506 to +0.0801 | +0.0477 to +0.0917 |
| LR | 90% | 2/15 | −0.0545 | −0.0767 to −0.0609 | −0.0868 to −0.0494 |
| RF | 90% | 4/15 | −0.0547 | −0.0758 to −0.0594 | −0.0851 to −0.0540 |

Against RF the forward and reverse mean differences are 0.0764 and 0.0665 on complete inputs and −0.0668 and −0.0729 at 90%. Endpoint directions survive these checks, though individual groups vary considerably. The groups share test records and the 60 example slots cover 51 distinct patients. An independent binomial test would be inappropriate.

[Order details](../results/metrics/stability/S1_orders.csv) · [Distribution and win counts](../results/metrics/stability/S1_summary.csv) · [Exclusions](../results/metrics/stability/S1_exclusions.csv). A group of −1 drops the entire fold.

## S2 and S4 · Can we locate the crossover?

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

## S3 · New supervised training sets

In each fold, sample 500, 500, 200, 200, 100 and 100 balanced sets for 4, 8, 12, 16, 24 and 32 records respectively, totaling 8,000 sets. Sample without replacement inside each set, allowing overlap across sets. Sizes within a draw are nested. Seeds combine 2026121805, fold and draw index. Use A5 preprocessing and defaults. Compute AUC within folds and mask repetitions before equal averaging.

To match the three sets per fold in A5, resample three of the fitted sets per fold with replacement and average across folds, repeating 5,000 times with seed components 20261218 and training size. The upper panels shade the middle 95% of these training-set averages. Both Qwen and test patients stay fixed. These ranges address different variation from S2 patient resampling and cannot simply be combined.

![Random subsets and fixed hyperparameter sensitivity](../results/figures/stability/sensitivity.png)

| Four labels | Missing | A5 | Random triple mean | Middle 95% | Below A5 | Below fixed Qwen |
|---|---|---|---|---|---|---|
| LR | 0% | 0.5942 | 0.6724 | [0.5928, 0.7420] | 2.84% | 100% |
| RF | 0% | 0.7189 | 0.7230 | [0.6565, 0.7817] | 43.38% | 99.06% |
| LR | 90% | 0.5526 | 0.5588 | [0.5320, 0.5833] | 31.30% | 0% |
| RF | 90% | 0.5522 | 0.5537 | [0.5301, 0.5754] | 45.04% | 0% |

**The original complete-input LR estimate sits near the lower tail.** Its paired gap of 0.1961 is sensitive to training record selection. Subtracting random triple means from fixed Qwen reduces the complete-input LR gap to 0.1179 and gives 0.0673 for RF. Both still beat Qwen at 90%. Using just one set per fold gives 99.20% and 89.60% below fixed Qwen on complete inputs. These conditional frequencies cannot substitute for a matched experiment changing both methods' labeled records. Fresh demonstration sets would require new inference.

In the [sampling summary](../results/metrics/stability/S3_summary.csv), single uses one set per fold and triples uses three. Below columns use strict inequalities.

## S5 · Do supervised model settings change the findings?

Reuse all 15 original A5 sequences at six training sizes. Vary LR alpha over 0.01, 0.1, 1, 10 and 100. RF uses 500 trees, minimum leaf size 1 and eight combinations of candidate features (square root or all), bootstrap (on or off) and depth (unlimited or 2). The defaults are LR index 2 and RF index 0. This adds 1,170 fits. The lower panels show all settings for four records. We did not select a new model on the test data.

With four records and complete inputs, LR ranges from 0.5753 to 0.6121 and RF from 0.6696 to 0.7228, below Qwen at 0.7903. At 90% LR ranges from 0.5526 to 0.5540 and RF from 0.5328 to 0.5546, above Qwen at 0.4823. All 13 settings retain the endpoint reversal. Turning off bootstrap alone changes complete-input RF AUC from 0.7189 to 0.7221. In the [full grid](../results/metrics/stability/S5_summary.csv), delta is fixed 4-shot minus the specified configuration.

## Reproduction and files

Use the [A5 environment](A5-A6.md#reproduction) and source ZIP. The first command fits models using eight CPU processes on the Mac. The second analyzes archived A5 draws and new predictions. Both write to outputs/stability. The audit also accepts that directory as an argument. Keep assertions enabled.

~~~sh
python -m src.stability_fit
python -m src.stability
python scripts/audit/audit_stability.py
python -m src.stability verify
~~~

- [Parameters and seeds](../results/metadata/stability/settings.json) · [Environment and hashes](../results/metadata/stability/manifest.json) · [Fit log](../results/logs/stability/training.log)
- [Scores](../results/predictions/stability/) use filenames with experiment, fold f and size n. Open with numpy.load. The ids array holds training sequences before sorting by ID. The row array joins [A5 masks](../results/metadata/limits/A6_masks.csv). LR and RF arrays index training set, configuration and test row. S3 has one configuration per model.
- [Cell AUC files](../results/metrics/stability/) use the same first two axes, then rate and repetition cells indexed by rate and rep. [Training resamples](../results/statistics/stability/) store single and triples by draw and ascending rate from 0 to 90. The indices array gives fold, draw and three selected set indices. The [original A5 draws](../results/statistics/limits/A5_deltas.npz) supply S2 and S4.
