# 实验编号与结果索引

[English](README.md) · [中文首页](../docs/README.zh-CN.md) · [研究报告](../docs/STUDY.zh-CN.md) · [复现指南](../docs/REPRODUCE.zh-CN.md) · [字段说明](#fields)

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

<a id="extensions"></a>

## 事后探索

| 实验 | 图表与指标 | 数据与统计 |
|---|---|---|
| [A5](../docs/STUDY.zh-CN.md#initial) | [图](figures/limits/A5.png) · [指标](metrics/limits/A5_summary.csv) | [预测](predictions/limits/) · [统计](statistics/limits/) |
| [A5-S1–S5](../docs/STUDY.zh-CN.md#checks) | [图](figures/stability/bands.png) · [指标](metrics/stability/) | [预测](predictions/stability/) · [统计](statistics/stability/) |
| [A5-S6](../docs/STUDY.zh-CN.md#s6) | [图](figures/s6/s6.png) · [指标](metrics/s6/summary.csv) | [预测](predictions/s6/) · [统计](statistics/s6/) |
| [A6](../docs/STUDY.zh-CN.md#a6) | [图](figures/limits/A6.png) · [指标](metrics/limits/A6_summary.csv) | [掩码](metadata/limits/A6_masks.csv) · [覆盖人数](metrics/limits/A6_coverage.csv) |
| [C4](../docs/STUDY.zh-CN.md#c4) | [图](figures/calibration/decisions.png) · [指标](metrics/calibration/summary.csv) | [预测](predictions/calibration/) · [统计](statistics/calibration/) |

<a id="fields"></a>

## 预测追溯与字段说明

### 追溯一条预测

1. 打开[零样本基准预测表](predictions/baseline/zero_shot.csv)。在 `row=0` 的记录中，`z0=22.875`，`z1=25.75`。两者之差为 2.875，因此判为标签 1。
2. 在[基准掩码表](metadata/masks/baseline.csv)中查找行号 0。跳过表头，第一条数据的行号就是 0。对应的记录为 `cleveland-1`，没有字段被遮蔽。连字符后的原始文件行号从 1 开始。可通过 `from src import data` 和 `data.panels()[1]` 读取 UCI 原始数据中的真实标签。
3. 在[外折划分表](metadata/splits/baseline.json)的测试列表中找到该记录，再按训练中心、外折和行号筛选[监督模型分数](predictions/baseline/supervised.csv)。同一条外部中心记录可能由多个已拟合模型分别评分。

### 关联键与字段

原研究的 14 张[预测表](predictions/)的前三列依次为训练来源 `source`、外折 `fold` 和提示配置 `configuration`。空白表示该维度不适用。各折共用零样本分数。监督模型按估计器和初始化编号分列。其余列保留原始小数字符串和列顺序。`row` 只在对应的输入表中有效。

| 预测组 | 如何按 `row` 关联 | 其他关联信息 |
|---|---|---|
| 基准与跨中心迁移 | [基准输入](metadata/masks/baseline.csv)，按从 0 开始的数据行位置 | [外折划分与示例](metadata/splits/baseline.json) |
| 缺失机制 | [机制对照输入](metadata/masks/mechanisms.csv)，按从 0 开始的数据行位置 | 包括 `kind`、`rate`、`rep`、`id`、`fold`。非负的 `a1_row` 指向相同配置的基准预测行。−1 表示由 A2 内部评分或复用。 |
| 训练量、决策机制与提示消融 | [扩展实验输入](metadata/masks/extensions.csv)，按继承自 A1 的显式 `row` 列 | [训练子集](metadata/splits/training_sizes.json)和[示例顺序](metadata/prompts/examples.json) |

将 `bits` 按十位字符串读取，以保留前导零。1 表示该字段被隐藏，字段顺序见 [data.py](../src/data.py)。`rate` 是可遮蔽字段的目标缺失百分比，`rep` 是掩码重复编号。只有 A2 固定年龄始终可见。100% 缺失条件用于一致性检查。

- **监督模型。** SVM 使用有向间隔，其余模型使用类别 1 的概率。MLP 各列对应五次不同的初始化。A3 列名包含模型、训练样本量和抽样编号。LR 贡献为对数几率的有符号变化。随机森林列记录分类分数及叶节点发生变化的树所占比例。
- **Qwen。** `z0` 与 `z1` 为两个数字标签的原始 logit。`mass` 是两者在全词表概率分布中的概率之和，`top` 为概率最高的 token ID。常规提示用 `z1 − z0`，反转标签后用 `z0 − z1`。配置 `2j` 使用第 j 组示例中的前 k 条，配置 `2j+1` 将这 k 条逆序排列。
- **汇总表。** 在[迁移指标表](metrics/distribution_shift/B1_B3_transfer.csv)中，`source` 为训练中心，`external` 为目标中心占比的百分数，`standard=1` 表示已将阳性率调整为源中心训练折的阳性率。[同时置信带](statistics/A1_bands.csv)仅适用于 A1。完整输入基准只有一次观测，所以掩码间标准差留空。
- **重复记录。** 在[配对错误表](metrics/error_analysis/A4_pairs.csv)中，`config=-1` 表示零样本。在[提示指标表](metrics/ablation/C1_C3_prompts.csv)中，翻转率空白表示没有可配对的对照条件。重复预测不能计为多个独立患者。

### A5 / A6

[全部图表](figures/limits/) · [全部指标](metrics/limits/)

[运行环境与哈希](metadata/limits/manifest.json) · [日志](logs/limits/run.log) · [分析代码](../src/limits.py)。A5 的 size=0 表示提示模型，order=−1 表示传统模型。A6 的 FourL 与 ZeroL 使用 C4-2L。逐条数据通过 row 关联原表。

### A5-S1–S5

[全部图表](figures/stability/) · [全部指标](metrics/stability/)

- [参数与种子](metadata/stability/settings.json) · [环境及哈希](metadata/stability/manifest.json) · [训练日志](logs/stability/training.log)
- [逐条预测](predictions/stability/)文件名含实验、外折 f 和训练量 n。用 numpy.load 打开，ids 为按 ID 排序训练前的抽样序列，row 对应 [A5 掩码](metadata/limits/A6_masks.csv)。LR 和 RF 数组依次按训练集、配置、测试行索引，S3 各模型仅一套配置。
- [分组 AUC](metrics/stability/)前两维相同，最后一维按 rate 和 rep 索引缺失率与掩码重复。[训练集重抽](statistics/stability/)文件中 single 与 triples 依次按抽样编号、0 至 90 的升序缺失率索引。indices 记录每折每次重抽的三个训练组编号。S2、S4 使用 [A5 原始抽样差值](statistics/limits/A5_deltas.npz)。

### A5-S6

[全部图表](figures/s6/) · [全部指标](metrics/s6/)

每个 Cleveland 外折保留原 A5 的组 0～2，另抽组 3～19。每组取同一训练折的两条阴性和两条阳性记录，LR 和 RF 在这四条记录上拟合，Qwen 使用正常标签映射，按正序和逆序分别评分。五折共新增 85 个组合。测试患者、掩码和划分沿用 A5，各组共享测试集。

- [分组和种子](metadata/s6/groups.csv)按 fold、group、position 标识示例，position 从 0 开始。[掩码](metadata/s6/masks.csv)覆盖 0%、30%、50%、60%、70%、80%、90%。完整输入仅一次，其余各五次。按 row 关联预测，bits 以十字符字符串读取。
- [GPU 预测](predictions/s6/gpu/)共 170 份，319,362 行。文件名 f0_g03_d1 表示第 0 折、第 3 组、逆序。d0 表示正序。阳性分数为 z1 − z0。[CPU 预测](predictions/s6/cpu.csv)含 159,681 行 LR、RF 配对概率，两个示例顺序共用同一条基线。
- [日志](logs/s6/)保留中断和恢复记录，最终 gpu.exit 为 0。[试跑](diagnostics/s6/)单独存放。[环境](metadata/s6/requirements.lock)和[模型来源](metadata/s6/model-source.json)记录推理条件。[清单](metadata/s6/manifest.json)按归档路径保留 191 个远端文件的 SHA-256。

new 仅含新增组，original 来自[原 A5 明细](metrics/limits/A5_detail.csv)，all 为合并结果。bootstrap.npz 中 new 和 all 依次按抽样编号、缺失率和对照模型索引，counts 按折记录示例组抽取次数。患者权重见 [C4 抽样文件](statistics/calibration/patients.npz)。首次变号跳过恰为零的差值，−1 表示未变号。各比例以全部 5,000 次抽样为分母。[复算日志](logs/s6/analysis.log) · [环境与哈希](metadata/s6/analysis.json)

### C4

[全部图表](figures/calibration/) · [全部指标](metrics/calibration/)

- [逐条分数](predictions/calibration/scores.csv)包含 99,687 行和 36,057 对映射。row 对应原掩码行，bits 应按字符串读取。零样本配置记 0，四样本配置 2j 和 2j+1 分别取第 j 组前四例的正序和逆序。p_ 和 h_ 前缀表示概率和硬分类。空值表示无对应映射或指标不适用。
- [子折分配](metadata/calibration/subfolds.csv) · [拟合参数](metadata/calibration/fits.csv) · [子折明细](metrics/calibration/supervised_detail.csv)
- [抽样次数矩阵](statistics/calibration/patients.npz)按 ids 排列 counts 的列。[配对差值](statistics/calibration/deltas.npz)用 s4_r60_L 这类键标记示例数、缺失率和方法，columns 给出指标顺序。

[独立清单](metadata/calibration/manifest.json)

## 实验来源与完整性

原 A1–D2 实验运行于 2026 年 12 月 15 日。[整理前的版本](https://github.com/WinstonMeursault/LLM-ML-Boundaries/tree/b12e3211ee3f8717834306b4d06fef19984c0fb267eebac8a498460308c8aa48/results)保留了实际运行时的源码快照和中间汇总。当前目录包含[运行配置](metadata/config.json)、[依赖清单](metadata/requirements.lock)、[调参结果](metadata/hyperparameters/)、[试跑记录](diagnostics/pilot/)和[运行日志](logs/)。

[完整性清单](manifest.json)记录发布文件的哈希，以及 239 个原始预测分片各自的 SHA-256 和换行格式。在仓库根目录运行 `python -m src.results verify` 即可检查文件。按[仅用 CPU 复算](../docs/REPRODUCE.zh-CN.md#3-仅用-cpu-复算)中的步骤可以还原分片并重新计算表格，无需下载模型。
