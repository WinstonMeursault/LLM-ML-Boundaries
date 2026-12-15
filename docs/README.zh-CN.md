# LLM-ML-Boundaries

[English](../README.md) · [实验设计](STUDY.md) · [复现指南](REPRODUCE.md) · [实验结果索引](../results/README.md)

这项机器学习与模式识别课程研究比较了六种全监督模型和 Qwen3.5-4B 的两种提示方法。核心问题是，当测试时可用的信息越来越少，大模型能否反超逻辑回归或随机森林？

**在 Cleveland 的 10 个缺失率梯度上，四组主要对照均未观察到 ROC-AUC 反转。** 更值得关注的是错误方向。4-shot 的准确率从 52.9% 升到 55.3%，同期漏报率却从 3.6% 升到 86.1%。只看准确率会低估信息缺失的影响。

![四组主要配对的 AUC 差值与同时置信带](../results/figures/paired_differences.png)

## 主实验

303 条 Cleveland 记录按标签分层五折。训练数据与提示示例保持完整，只对测试记录的 10 个字段施加随机遮蔽。下表为折、掩码重复和适用的示例配置上的平均 ROC-AUC。

| 方法 | 完整输入 | 缺失 50% | 缺失 90% |
|---|---:|---:|---:|
| 逻辑回归 | 0.8802 | 0.7736 | 0.6277 |
| 随机森林 | 0.8691 | 0.7687 | 0.6241 |
| Qwen 零样本 | 0.7361 | 0.5881 | 0.4746 |
| Qwen 4-shot | 0.7903 | 0.6373 | 0.4823 |

5,000 次配对重采样中，四个配对、十个梯度的差值同时置信带上界均低于零。区间固定了模型、掩码和示例，未计入重新训练的不确定性。结论限于本数据、提示和标注预算。

## 深入实验

- **缺失机制**　[对照曲线](../results/figures/missing_mechanisms.png)中年龄始终可见，缺失率按其余九项计算。50% 梯度下，4-shot 从 MCAR 的 0.6431 降至 MNAR 的 0.5300。
- **训练量**　[32 至完整训练集](../results/figures/training_size.png)均未出现主要配对的平均 AUC 交叉。不能据此外推更小训练集。
- **跨中心**　[双向迁移](../results/metrics/distribution_shift/B1_B3_transfer.csv)使用 261 条完整 Hungary 记录。迁移方向会影响结果，中心间还可能存在记录方式差异。
- **提示消融**　[匿名化、标签互换和示例数量](../results/figures/prompt_ablations.png)中，匿名化使完整输入零样本 AUC 从 0.7361 降到 0.4187，4-shot 则变为 0.7930。这项操作同时改变字段名、单位和类别文字。
- **决策机制**　[随机森林处理缺失的两种方式](../results/metrics/sample_efficiency/A3_D1_performance.csv)在 90% 缺失时得到不同取舍。原生路由提高了 AUC，也让漏报率从 36.15% 增至 82.02%。

所有表格都能直接查看。仅复算指标无需下载模型。若要重新推理，请按[复现指南](REPRODUCE.md)准备数据和模型。代码使用 [AGPL v3](../LICENSE)，UCI 数据按 [CC BY 4.0 单独署名](STUDY.md#data-and-attribution)。实验仅用于教学与研究，不能用于临床决策。


## 仓库导航

[实验源码](../src/) · [配置与依赖](../config/) · [启动脚本](../scripts/) · [输入核查](../scripts/audit/) · [核查日志](../results/diagnostics/audit/) · [结果文件说明](FILES.md)

使用 `python -m src.results verify` 可检查全部已发布数据的 SHA-256。按复现指南准备环境和原始数据后，运行 `python -m src.results replay` 可在临时目录还原预测并复算 23 张统计表。新实验写入 `outputs/`，不会覆盖已发布结果。
