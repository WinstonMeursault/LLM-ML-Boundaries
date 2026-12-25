# 实验编号与结果索引

[English](README.md) · [实验设计](../docs/STUDY.zh-CN.md) · [字段说明](../docs/FILES.zh-CN.md) · [复现指南](../docs/REPRODUCE.zh-CN.md) · [中文首页](../docs/README.zh-CN.md) · [C4 事后校正实验](../docs/C4.zh-CN.md) · [A5-S6](../docs/A5-S6.zh-CN.md)

以下 12 项实验采用相同的冠心病二分类任务，以 Cleveland 为主要数据来源，跨中心实验还使用 Hungary 数据。**在 A1 测试的全部缺失率梯度上，四组主要对照的 ROC-AUC 均未发生优势反转。** 解读准确率曲线时，请结合[配对差值图](figures/paired_differences.png)。

A 组研究信息缺失与训练样本量，B 组研究跨中心迁移，C 组研究提示设计，D 组研究传统模型的决策机制。表中的 **C2** 指标签映射反转实验，课程题号 C2 则指整个项目。

| 实验编号与名称 | 主要结果 | 对应数据 |
|---|---|---|
| A1 · 完全随机缺失 | [性能指标](metrics/missingness/A1_performance.csv) · [平均退化量](metrics/missingness/A1_robustness.csv) | [基准预测](predictions/baseline/) · [同时置信带](statistics/A1_bands.csv) |
| A2 · MCAR、MAR、MNAR 缺失机制对照 | [对照图](figures/missing_mechanisms.png) · [指标](metrics/missingness/A2_mechanisms.csv) | [预测记录](predictions/missing_mechanisms/) · [掩码核查](diagnostics/masks/) |
| A3 · 监督训练样本量 | [热力图](figures/training_size.png) · [性能差值](metrics/sample_efficiency/A3_differences.csv) | [预测分数](predictions/sample_efficiency/training_sizes.csv) · [训练子集](metadata/splits/training_sizes.json) |
| A4 · 70% 和 90% 缺失率下的错误分析 | [错误计数](metrics/error_analysis/A4_counts.csv) · [抽样案例](metrics/error_analysis/A4_cases.csv) | [配对判定](metrics/error_analysis/A4_pairs.csv) |
| B1 · Cleveland → Hungary 正向迁移 | [迁移曲线](figures/missingness_and_transfer.png) | [迁移表](metrics/distribution_shift/B1_B3_transfer.csv)，筛选 `source=cleveland` |
| B2 · 阳性率标准化 | [迁移表](metrics/distribution_shift/B1_B3_transfer.csv)，筛选 `standard=1` | [各折指标](metrics/distribution_shift/B1_B3_detail.csv) |
| B3 · Hungary → Cleveland 反向迁移 | [迁移表](metrics/distribution_shift/B1_B3_transfer.csv)，筛选 `source=hungarian` | [数据划分](metadata/splits/baseline.json) |
| C1 · 特征语义消融 | [提示对比图](figures/prompt_ablations.png) | [匿名化提示示例](metadata/prompts/) · [预测分数](predictions/ablation/) |
| C2 · 分类标签映射反转 | [预测方向变化](metrics/ablation/C1_C3_prompts.csv) | [提示质量检查](metrics/ablation/C1_C3_quality.csv) |
| C3 · 提示示例数量消融 | [0、2、4、8 个示例的对照](metrics/ablation/C1_C3_prompts.csv) | [示例及顺序](metadata/prompts/examples.json) |
| D1 · 随机森林缺失值处理策略 | [统计插补与原生 NaN 路由](metrics/sample_efficiency/A3_D1_performance.csv) | [随机森林与 LR 诊断数据](predictions/interpretability/contributions_and_routing.csv) |
| D2 · 传统模型决策机制 | [特征贡献与叶节点变化](metrics/interpretability/D2_mechanisms.csv) | [各折指标](metrics/interpretability/D2_detail.csv) |

[A5-S6 · 扩大配对验证](../docs/A5-S6.zh-CN.md) · [性能图](figures/s6/s6.png) · [汇总](metrics/s6/summary.csv) · [区间及抽样](statistics/s6/) · [原始预测](predictions/s6/)

[A5-S1～S5 · 统计验证](../docs/A5-stability.zh-CN.md)包括[逐条预测](predictions/stability/)、[指标](metrics/stability/)、[抽样分布](statistics/stability/)与[图表](figures/stability/)。

[A5–A6 · 极小样本与剩余字段](../docs/A5-A6.zh-CN.md)为独立事后探索，见[逐条预测](predictions/limits/)、[分层指标](metrics/limits/)、[配对区间](statistics/limits/)和[图表](figures/limits/)。

另一项事后探索 [C4 · 标签偏好校正](../docs/C4.zh-CN.md)，单独保存[逐条分数](predictions/calibration/)、[指标](metrics/calibration/)、[抽样与区间](statistics/calibration/)、[图表](figures/calibration/)和[独立清单](metadata/calibration/manifest.json)。

## 实验来源与完整性

本次发布的实验运行于 2026 年 12 月 15 日。[整理前的版本](https://github.com/WinstonMeursault/LLM-ML-Boundaries/tree/b12e3211ee3f8717834306b4d06fef19984c0fb267eebac8a498460308c8aa48/results)保留了实际运行时的源码快照和中间汇总。当前目录包含[运行配置](metadata/config.json)、[依赖清单](metadata/requirements.lock)、[调参结果](metadata/hyperparameters/)、[试跑记录](diagnostics/pilot/)和[运行日志](logs/)。

[完整性清单](manifest.json)记录发布文件的哈希，以及 239 个原始预测分片各自的 SHA-256 和换行格式。在仓库根目录运行 `python -m src.results verify` 即可检查文件。按[仅用 CPU 复算](../docs/REPRODUCE.zh-CN.md#3-仅用-cpu-复算)中的步骤可以还原分片并重新计算表格，无需下载模型。
