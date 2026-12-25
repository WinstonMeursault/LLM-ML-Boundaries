# 实验结果文件说明

[English](FILES.md) · [结果索引](../results/README.zh-CN.md) · [实验设计](STUDY.zh-CN.md) · [复现指南](REPRODUCE.zh-CN.md) · [C4 事后校正实验](C4.zh-CN.md) · [A5–A6](A5-A6.zh-CN.md) · [A5-S1–S5](A5-stability.zh-CN.md) · [A5-S6](A5-S6.zh-CN.md)

## 追溯一条预测

1. 打开[零样本基准预测表](../results/predictions/baseline/zero_shot.csv)。在 `row=0` 的记录中，`z0=22.875`，`z1=25.75`。两者之差为 2.875，因此判为标签 1。
2. 在[基准掩码表](../results/metadata/masks/baseline.csv)中查找行号 0。跳过表头，第一条数据的行号就是 0。对应的记录为 `cleveland-1`，没有字段被遮蔽。连字符后的原始文件行号从 1 开始。可通过 `from src import data` 和 `data.panels()[1]` 读取 UCI 原始数据中的真实标签。
3. 在[外折划分表](../results/metadata/splits/baseline.json)的测试列表中找到该记录，再按训练中心、外折和行号筛选[监督模型分数](../results/predictions/baseline/supervised.csv)。同一条外部中心记录可能由多个已拟合模型分别评分。

## 关联键与字段

原研究的 14 张[预测表](../results/predictions/)的前三列依次为训练来源 `source`、外折 `fold` 和提示配置 `configuration`。空白表示该维度不适用。各折共用零样本分数。监督模型按估计器和初始化编号分列。其余列保留原始小数字符串和列顺序。`row` 只在对应的输入表中有效。

| 预测组 | 如何按 `row` 关联 | 其他关联信息 |
|---|---|---|
| 基准与跨中心迁移 | [基准输入](../results/metadata/masks/baseline.csv)，按从 0 开始的数据行位置 | [外折划分与示例](../results/metadata/splits/baseline.json) |
| 缺失机制 | [机制对照输入](../results/metadata/masks/mechanisms.csv)，按从 0 开始的数据行位置 | 包括 `kind`、`rate`、`rep`、`id`、`fold`。非负的 `a1_row` 指向相同配置的基准预测行。−1 表示由 A2 内部评分或复用。 |
| 训练量、决策机制与提示消融 | [扩展实验输入](../results/metadata/masks/extensions.csv)，按继承自 A1 的显式 `row` 列 | [训练子集](../results/metadata/splits/training_sizes.json)和[示例顺序](../results/metadata/prompts/examples.json) |

将 `bits` 按十位字符串读取，以保留前导零。1 表示该字段被隐藏，字段顺序见 [data.py](../src/data.py)。`rate` 是可遮蔽字段的目标缺失百分比，`rep` 是掩码重复编号。只有 A2 固定年龄始终可见。100% 缺失条件用于一致性检查。

- **监督模型。** SVM 使用有向间隔，其余模型使用类别 1 的概率。MLP 各列对应五次不同的初始化。A3 列名包含模型、训练样本量和抽样编号。LR 贡献为对数几率的有符号变化。随机森林列记录分类分数及叶节点发生变化的树所占比例。
- **Qwen。** `z0` 与 `z1` 为两个数字标签的原始 logit。`mass` 是两者在全词表概率分布中的概率之和，`top` 为概率最高的 token ID。常规提示用 `z1 − z0`，反转标签后用 `z0 − z1`。配置 `2j` 使用第 j 组示例中的前 k 条，配置 `2j+1` 将这 k 条逆序排列。
- **汇总表。** 在[迁移指标表](../results/metrics/distribution_shift/B1_B3_transfer.csv)中，`source` 为训练中心，`external` 为目标中心占比的百分数，`standard=1` 表示已将阳性率调整为源中心训练折的阳性率。[同时置信带](../results/statistics/A1_bands.csv)仅适用于 A1。完整输入基准只有一次观测，所以掩码间标准差留空。
- **重复记录。** 在[配对错误表](../results/metrics/error_analysis/A4_pairs.csv)中，`config=-1` 表示零样本。在[提示指标表](../results/metrics/ablation/C1_C3_prompts.csv)中，翻转率空白表示没有可配对的对照条件。重复预测不能计为多个独立患者。
