# Reproducing the experiments

[Overview](../README.md) · [Methods and attribution](STUDY.md) · [Output dictionary](FILES.md)

Run all commands from the repository root in Windows CMD. The recorded setup used Python 3.12.16 on Windows, PyTorch 2.14.1+cu130, Transformers 5.27.1, scikit-learn 1.10.0 and an RTX 5080 Laptop with 16 GB VRAM. The main seed is 20261215. The supplied [configuration](../config/config.json) and [environment snapshot](../config/requirements.lock) correspond to the archived runs.

## 1. Inspect the saved results

Reading [A1](../results/stages123/complete/a1.csv), [A2](../results/a2/complete/metrics.csv) or the [prompt ablations](../results/extensions/summary/prompts.csv) requires no Python installation. To recompute summaries from individual predictions, use a disposable checkout. The scripts write to fixed output paths and can replace tracked tables and figures.

## 2. Prepare the shared inputs

Use a Python 3.12 virtual environment. The following CPU-only packages suffice for the summary commands. Keep the original lock file in place because the run snapshots check its contents.

```bat
py -3.12 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install numpy==2.5.4 pandas==3.1.2 scipy==1.18.1 scikit-learn==1.10.0 matplotlib==3.11.2
if not exist data\raw mkdir data\raw
curl.exe -fL "https://archive.ics.uci.edu/static/public/45/heart+disease.zip" -o data\raw\heart.zip
python scripts\audit\audit_centers.py data\raw\heart.zip
```

The [source archive](https://archive.ics.uci.edu/static/public/45/heart+disease.zip) must have SHA-256  `b17cd273da9ce1caa4710fce80227ea454d4dbf9fcbc8e6a9121672751563adc`. If verification fails, check the source version before proceeding. Never disable assertions with Python's optimization flag.

## 3. CPU-only replay

Leave the tracked results in place. No Qwen weights or GPU are used in this step.

```bat
python -c "from src import analysis; analysis.validate(); analysis.charts(analysis.evaluate())"
python -m src.a2_summary
python -m src.extension_summary cpu errors gpu
```

Here `gpu` names the set of scores to summarize. It does not load the model. Compare output with the [published tables](FILES.md). A1 checks that unweighted positive-negative pair matrices reproduce the original AUC differences before applying the bootstrap. A2 checks the zero-missingness anchors and reused prediction rows.

## 4. Fresh training and inference

Use a separate checkout. In addition to step 2, install the recorded GPU environment and place the full [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) checkpoint and tokenizer under `models\Qwen3.5-4B\`. Neither the weights nor the private machine's activation script are distributed. The lock is an environment snapshot, so exact wheel availability depends on the platform and package indexes.

```bat
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 -r config\requirements.lock
set HF_HUB_OFFLINE=1
set USE_HUB_KERNELS=0
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
python scripts\audit\audit_tokens.py
```

**Move the archive aside before fresh inference.** An existing score shard can cause inference to be skipped. Use a new checkout without an existing `results_reference` directory. Leave the reference data intact until you have checked the new run.

```bat
ren results results_reference
python -m src.data
python -m src.ml
python -m src.llm
python -m src.analysis
```

These four Python entry points run the small pilot. Review `results\pilot\speed.csv` and verify VRAM headroom. Then execute each block in order, stopping on any error. The command files start independent CPU and GPU jobs. Wait for both completion markers before summarizing.

```bat
call scripts\stages.cmd
python -c "from src import analysis; analysis.validate(); analysis.charts(analysis.evaluate())"

call scripts\a2.cmd
python -m src.a2_summary

call scripts\extensions.cmd
python -m src.extension_summary cpu errors gpu
```

The first stage supplies the splits, scores and search parameters needed later. To resume an interrupted run, confirm the old processes are no longer active and run only the relevant command file with the same inputs. Do not rename the results folder again. A2 and the extensions can recompute CPU work on restart.

The original runs used BF16 on one GPU, without quantization or CPU offload. Inputs shared across conditions are scored once per identical prompt configuration. Small numerical changes from batching or hardware can change decisions near zero. Timings and exact floating-point outputs are not portable guarantees.
