# LLM-ML-Boundaries

[English](../README.md) · [研究报告](STUDY.zh-CN.md) · [复现指南](REPRODUCE.zh-CN.md) · [实验索引与字段说明](../results/README.zh-CN.md) · [A5](STUDY.zh-CN.md#a5) · [C4](STUDY.zh-CN.md#c4)

这项机器学习与模式识别课程研究比较了六种全监督模型和 Qwen3.5-4B 的两种提示方法。核心问题是，当测试时可用的信息越来越少，大模型能否反超逻辑回归或随机森林？

**在 Cleveland 的 10 个缺失率梯度上，四组主要对照均未观察到 ROC-AUC 反转。** 更值得关注的是错误方向。4-shot 的准确率从 52.9% 升到 55.3%，同期漏报率却从 3.6% 升到 86.1%。只看准确率会低估信息缺失的影响。

![缺失率和双向跨中心迁移下的 ROC-AUC 与预测偏倚](../results/figures/missingness_and_transfer.png)

## 主实验

303 条 Cleveland 记录按标签分层五折。训练数据与提示示例保持完整，只对测试记录的 10 个字段施加随机遮蔽。下表为折、掩码重复和适用的示例配置上的平均 ROC-AUC。

| 方法 | 完整输入 | 缺失 50% | 缺失 90% |
|---|---:|---:|---:|
| 逻辑回归 | 0.8802 | 0.7736 | 0.6277 |
| 随机森林 | 0.8691 | 0.7687 | 0.6241 |
| Qwen 零样本 | 0.7361 | 0.5881 | 0.4746 |
| Qwen 4-shot | 0.7903 | 0.6373 | 0.4823 |

以 Qwen 的 AUC 减去对应监督模型的 AUC。根据 5,000 次配对重采样估计的近似 95% 同时置信带，在四个配对和十个梯度上，全部 40 个上界均低于零。区间固定了模型、掩码和示例，未计入重新训练的不确定性。结论限于本数据、提示和标注预算。

[八组方法的完整指标](../results/metrics/missingness/A1_performance.csv) · [配对差值图](../results/figures/paired_differences.png) · [同时置信带](../results/statistics/A1_bands.csv)

## 按研究问题查找实验

| 研究问题 | 实验依据 |
|---|---|
| A1–A2 · 缺失机制会影响结果吗？ | [三种缺失机制](../results/figures/missing_mechanisms.png)与[掩码核查](../results/diagnostics/masks/by_record.csv) |
| A3–A4 · 只用 32 条记录训练会怎样？哪些样本的预测方向会改变？ | [训练量热力图](../results/figures/training_size.png)与[配对错误](../results/metrics/error_analysis/A4_counts.csv) |
| A5 · 同样四条标注记录下，优势会反转吗？ | [初始比较与稳定性检查](STUDY.zh-CN.md#a5) · [新增 85 组配对验证](STUDY.zh-CN.md#s6) |
| A6 · 只剩一个字段时，哪些信息仍有用？ | [可见字段分层分析](STUDY.zh-CN.md#a6) |
| B1–B3 · 交换源中心和目标中心后结果如何变化？ | [双向迁移与阳性率标准化](../results/metrics/distribution_shift/B1_B3_transfer.csv) |
| C1–C3 · 字段名称、标签映射和示例数量对 Qwen 有何影响？ | [提示消融对照图](../results/figures/prompt_ablations.png)与[指标](../results/metrics/ablation/C1_C3_prompts.csv) |
| C4 · 事后探索，校正标签偏好能否减少错误？ | [对称化结果](STUDY.zh-CN.md#c4)显示四样本完整输入准确率从 52.91% 升至 61.10%，高缺失时漏报增加。 |
| D1–D2 · 统计插补和树节点路由如何影响错误分布？ | [路由结果](../results/metrics/sample_efficiency/A3_D1_performance.csv)与[特征贡献](../results/metrics/interpretability/D2_mechanisms.csv) |

## 进一步发现

- **缺失机制。** 年龄始终可见、其余九项缺失率为 50% 时，4-shot 的 AUC 从 MCAR 的 0.6431 降至 MNAR 的 0.5300。
- **训练量。** 从 32 条记录到完整训练折，主要配对的平均 AUC 差值均未变号。A5 单独测试更小的平衡训练集。
- **跨中心迁移。** 实验纳入了 261 条完整的 Hungary 记录。迁移方向会影响结果，中心间的记录方式差异也可能产生影响。
- **提示消融。** 同时移除字段名、单位和类别文字后，完整输入下零样本 AUC 从 0.7361 降至 0.4187，4-shot 从 0.7903 变为 0.7930。
- **随机森林路由。** 在 90% 缺失时，原生路由提高了 AUC，但漏报率也从 36.15% 增至 82.02%。

## 仓库导航

| 目录 | 内容 |
|---|---|
| [src/](../src/) | 数据处理、监督模型、Qwen 评分与分析的 Python 模块 |
| [scripts/](../scripts/) | Windows 启动脚本与[输入核查](../scripts/audit/) |
| [config/](../config/) | 实验参数与依赖版本 |
| [docs/](./) | 中英文研究报告和复现指南 |
| [results/](../results/) | 预测、汇总表、图表、[核查日志](../results/diagnostics/audit/)和运行元数据 |

## 使用已发布的结果

查看[字段说明](../results/README.zh-CN.md#fields)或[事后实验复算步骤](REPRODUCE.zh-CN.md#extensions)。

[实验索引与字段说明](../results/README.zh-CN.md)列出了每项实验的表格、图表和原始分数。新实验写入 Git 忽略的 `outputs/` 目录。[复现指南](REPRODUCE.zh-CN.md)分别介绍了如何使用 CPU 复算已保存的预测，以及如何在 Windows 和 CUDA 环境下完整重跑。原实验在单块 RTX 5080 Laptop GPU 上以 BF16 精度运行。模型权重和原始数据压缩包需单独下载。

使用 `python -m src.results verify` 可检查原 A1–D2 文件的 SHA-256。准备好依赖和原始数据后，运行 `python -m src.results replay` 可在临时目录中还原预测，并核对重新计算的 23 张表格。

本项目用于机器学习与模式识别课程研究。分类分数未经临床风险校准，不能用于临床决策。代码采用 [AGPL v3](../LICENSE) 许可证。[UCI Heart Disease 数据集](https://doi.org/10.24432/C52P4X)和衍生数据另有[署名与许可要求](STUDY.zh-CN.md#data)。
