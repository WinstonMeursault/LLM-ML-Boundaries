# 实验复现指南

[English](REPRODUCE.md) · [项目首页](README.zh-CN.md) · [研究报告](STUDY.zh-CN.md) · [A5](STUDY.zh-CN.md#a5) · [C4](STUDY.zh-CN.md#c4) · [结果与字段](../results/README.zh-CN.md)

A1–D2 的命令均在 Windows CMD 中从仓库根目录执行。原实验使用 Windows、Python 3.12.16、PyTorch 2.14.1+cu130、Transformers 5.27.1、scikit-learn 1.10.0，以及一块配备 16 GB 显存的 RTX 5080 Laptop GPU。主随机种子为 `20261215`。仓库中的[实验配置](../config/config.json)和[依赖快照](../config/requirements.lock)对应已发布的实验。

[直接复算事后实验](#extensions)

## 1. 查看已保存的结果

直接查看 [A1](../results/metrics/missingness/A1_performance.csv)、[A2](../results/metrics/missingness/A2_mechanisms.csv) 或[提示消融](../results/metrics/ablation/C1_C3_prompts.csv)无需安装 Python。若只想校验原 A1–D2 文件，使用 Python 标准库即可执行 `python -m src.results verify`。临时文件和新实验写入 Git 忽略的 `outputs/` 目录。

## 2. 准备公共输入

使用 Python 3.12 虚拟环境。仅用 CPU 复算指标时，安装下列依赖即可。请保留原始依赖锁文件，续跑时会核对其内容。

```bat
py -3.12 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install numpy==2.5.4 pandas==3.1.2 scipy==1.18.1 scikit-learn==1.10.0 matplotlib==3.11.2
if not exist data\raw mkdir data\raw
curl.exe -fL "https://archive.ics.uci.edu/static/public/45/heart+disease.zip" -o data\raw\heart.zip
python scripts\audit\audit_centers.py data\raw\heart.zip
```

[原始数据包](https://archive.ics.uci.edu/static/public/45/heart+disease.zip)的 SHA-256 应为 `b17cd273da9ce1caa4710fce80227ea454d4dbf9fcbc8e6a9121672751563adc`。如果校验失败，请先核对数据版本。请勿使用 Python 优化参数关闭断言。

## 3. 仅用 CPU 复算

完成第 2 步后运行以下命令，无需模型权重或 GPU。

```bat
python -m src.results replay
```

复算程序先按 SHA-256 清单核验发布文件，在临时目录中还原 239 个预测分片，并逐一核对原始哈希。随后重新生成[最终表格](../results/README.zh-CN.md)和图表，逐字节比对全部 23 张 CSV 表，最后清理临时文件。已发布的文件保持不变。若要精确比对，请采用原实验的 Windows 环境。数值库和 CSV 换行符差异都可能导致字节不同。

## 4. 重新训练与推理

请在独立的仓库副本中操作。完成第 2 步后，安装原实验使用的 GPU 环境，并把完整的 [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) 权重与分词器放在 `models\Qwen3.5-4B\`。仓库不提供权重或实验机器的私有环境激活脚本。锁文件记录的是当时的环境，能否安装完全相同的预编译包取决于平台和软件包索引。

```bat
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 -r config\requirements.lock
set HF_HUB_OFFLINE=1
set USE_HUB_KERNELS=0
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
python scripts\audit\audit_tokens.py
```

从空的 `outputs/` 目录开始。如果需要独立重跑，先将上次的运行目录移至其他位置。保留已发布的 `results/` 目录。

```bat
python -m src.data
python -m src.ml
python -m src.llm
python -m src.analysis
```

以上四条命令用于小规模试跑。查看 `outputs\pilot\speed.csv` 并确认显存余量。随后按顺序运行下列三组命令，遇到错误立即停止。每个 CMD 脚本会分别启动 CPU 和 GPU 进程。确认两者均已写入完成标记，再汇总结果。

```bat
call scripts\stages.cmd
python -c "from src import analysis; analysis.validate(); analysis.charts(analysis.evaluate())"

call scripts\a2.cmd
python -m src.a2_summary

call scripts\extensions.cmd
python -m src.extension_summary cpu errors gpu
```

第一阶段生成后续实验所需的划分、预测分数和调参结果。断点续跑前，先确认旧进程已经退出，再使用相同输入重新执行所需阶段的 CMD 脚本。A2 和扩展实验重启时可能重新计算 CPU 任务。

原实验使用单卡 BF16 推理，未使用量化或 CPU 卸载。同一提示配置下的相同输入只评分一次。硬件或批大小带来的微小数值差异可能改变阈值附近的判定。不同环境下的耗时和浮点结果未必完全一致。

## 5. 发布新一轮结果

三个阶段全部完成后，执行 `python -m src.results publish`。该命令在 `outputs/published/` 生成待发布文件，检查能否无损还原预测分片。若该目录已经存在，程序会拒绝覆盖。替换已发布文件之前，请先检查候选结果，并更新结果索引中的实验来源信息。若 `outputs/pilot/` 和 `outputs/audit/` 中有试跑和核查文件，程序也会一并收录。公开前请检查日志是否含有敏感信息。

<a id="extensions"></a>

## 6. 事后实验的复算与核验

从仓库根目录运行。各模块从 results 读取已发布的数据，将复算结果写到 outputs 下。请保留 Python 断言。C4、A5/A6 和 S1～S5 使用下列 CPU 依赖，S6 使用第 2 节列出的版本。除 C4 外，还需第 2 节的原始数据包。

### C4

~~~sh
python -m pip install numpy==2.5.5 pandas==3.1.2 scipy==1.18.1 scikit-learn==1.10.0 matplotlib==3.11.2
python -m src.calibration
python scripts/audit/audit_calibration.py outputs/c4
python -m src.calibration verify
~~~

仅使用已发布的 Cleveland 表，无需模型、GPU 或原始压缩包。Mac CPU，Python 3.12.16，随机种子 20261216，子折种子另加外折编号。第二条命令写入 outputs/c4，最后一条检查已发布版本。请保持 Python 断言启用。[版本及哈希](../results/metadata/calibration/manifest.json) · [日志](../results/logs/calibration/run.log) · [计算代码](../src/calibration.py)

### A5 / A6

在 CPU 上重算到 outputs/limits，再检查发布文件。

~~~sh
python -m src.limits
python scripts/audit/audit_limits.py outputs/limits
python -m src.calibration verify
python -m src.limits verify
~~~

### A5-S1–S5

第一条命令在 Mac 上用八个 CPU 进程拟合，第二条分析 A5 已有抽样和新增预测，均写入 outputs/stability。审计命令也可指定该目录。保持 Python 断言开启。

~~~sh
python -m src.stability_fit
python -m src.stability
python scripts/audit/audit_stability.py
python -m src.stability verify
~~~

### A5-S6

依次核对输入、复算到 outputs/s6、独立检查归档。只需 CPU。

~~~sh
python -m src.s6_summary verify
python -m src.s6_analysis
python scripts/audit/audit_s6.py
~~~

重跑推理需在独立的 Windows 工作区按复现指南准备离线模型和 `env.cmd`。先运行 `python -m src.s6 cpu` 和 `python -m src.s6 pilot`，核对试跑后执行 `scripts\s6.cmd`。新输出写入 outputs/s6，归档校验与汇总始终读取 results。
