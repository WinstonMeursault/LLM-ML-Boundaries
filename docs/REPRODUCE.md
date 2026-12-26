# Reproducing the experiments

[中文版](REPRODUCE.zh-CN.md) · [Overview](../README.md) · [Research report](STUDY.md) · [A5](STUDY.md#a5) · [C4](STUDY.md#c4) · [Results and fields](../results/README.md)

For A1–D2, run all commands from the repository root in Windows CMD. The recorded setup used Python 3.12.16 on Windows, PyTorch 2.14.1+cu130, Transformers 5.27.1, scikit-learn 1.10.0 and an RTX 5080 Laptop with 16 GB VRAM. The main seed is 20261215. The supplied [configuration](../config/config.json) and [environment snapshot](../config/requirements.lock) correspond to the archived runs.

[Jump to the post-hoc studies](#extensions)

## 1. Inspect the saved results

Reading [A1](../results/metrics/missingness/A1_performance.csv), [A2](../results/metrics/missingness/A2_mechanisms.csv) or the [prompt ablations](../results/metrics/ablation/C1_C3_prompts.csv) requires no Python installation. Verify the original A1–D2 artifacts with `python -m src.results verify` using Python alone. Temporary files and new runs go under the ignored `outputs/` directory.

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

Run the following command after step 2. It needs no model weights or GPU.

```bat
python -m src.results replay
```

The A1–D2 replay verifies the published SHA-256 manifest, reconstructs all 239 prediction shards in a temporary directory, and checks each against its original digest. It then regenerates the [final tables](../results/README.md) and figures, compares all 23 CSV tables byte for byte, and removes the temporary files. Use the recorded Windows environment for exact comparisons. Different numerical libraries or CSV line endings can cause byte differences. The published tables remain untouched.

## 4. Fresh training and inference

Use a separate checkout. In addition to step 2, install the recorded GPU environment and place the full [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) checkpoint and tokenizer under `models\Qwen3.5-4B\`. Neither the weights nor the private machine's activation script are distributed. The lock is an environment snapshot, so exact wheel availability depends on the platform and package indexes.

```bat
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 -r config\requirements.lock
set HF_HUB_OFFLINE=1
set USE_HUB_KERNELS=0
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
python scripts\audit\audit_tokens.py
```

Start with an empty `outputs/` directory. For an independent repeat, move any previous working directory aside first. The published `results/` directory stays in place.

```bat
python -m src.data
python -m src.ml
python -m src.llm
python -m src.analysis
```

These four Python entry points run the small pilot. Review `outputs\pilot\speed.csv` and verify VRAM headroom. Then execute each block in order, stopping on any error. The command files start independent CPU and GPU jobs. Wait for both completion markers before summarizing.

```bat
call scripts\stages.cmd
python -c "from src import analysis; analysis.validate(); analysis.charts(analysis.evaluate())"

call scripts\a2.cmd
python -m src.a2_summary

call scripts\extensions.cmd
python -m src.extension_summary cpu errors gpu
```

The first stage supplies the splits, scores and search parameters needed later. To resume an interrupted run, confirm the old processes are no longer active and run only the relevant command file with the same inputs. A2 and the extensions can recompute CPU work on restart.

The original runs used BF16 on one GPU, without quantization or CPU offload. Inputs shared across conditions are scored once per identical prompt configuration. Small numerical changes from batching or hardware can change decisions near zero. Timings and exact floating-point outputs are not portable guarantees.

## 5. Publish a new run

After all three blocks complete, run `python -m src.results publish`. It builds a candidate under `outputs/published/`, checks the prediction round trip, and refuses to overwrite an existing candidate. Inspect the candidate before replacing any published artifacts. Review the results index and update its provenance for a new run. Pilot and audit files are included when present in `outputs/pilot/` and `outputs/audit/`. Only publish logs that are safe to share.

<a id="extensions"></a>

## 6. Replay and verify the post-hoc studies

Run from the repository root with assertions enabled. Each module reads published inputs from results and writes to outputs. Use the CPU dependencies below for C4, A5/A6 and S1–S5. S6 uses the versions in section 2. All except C4 need the source ZIP from section 2.

### C4

~~~sh
python -m pip install numpy==2.5.5 pandas==3.1.2 scipy==1.18.1 scikit-learn==1.10.0 matplotlib==3.11.2
python -m src.calibration
python scripts/audit/audit_calibration.py outputs/c4
python -m src.calibration verify
~~~

Only the published Cleveland tables are needed. No weights, GPU or original ZIP are required. Mac CPU, Python 3.12.16, seed 20261216 plus the fold number for subfolds. The second command writes to outputs/c4. The last checks the publication. Keep Python assertions enabled. [Versions and hashes](../results/metadata/calibration/manifest.json) · [Log](../results/logs/calibration/run.log) · [Code](../src/calibration.py)

### A5 / A6

Replay on CPU into outputs/limits, then check the archive.

~~~sh
python -m src.limits
python scripts/audit/audit_limits.py outputs/limits
python -m src.calibration verify
python -m src.limits verify
~~~

### A5-S1–S5

The first command fits models using eight CPU processes on the Mac. The second analyzes archived A5 draws and new predictions. Both write to outputs/stability. The audit also accepts that directory as an argument. Keep assertions enabled.

~~~sh
python -m src.stability_fit
python -m src.stability
python scripts/audit/audit_stability.py
python -m src.stability verify
~~~

### A5-S6

Check inputs, replay into outputs/s6 and independently audit the archive on CPU.

~~~sh
python -m src.s6_summary verify
python -m src.s6_analysis
python scripts/audit/audit_s6.py
~~~

For fresh inference prepare offline weights and `env.cmd` in a separate Windows workspace using the reproduction guide. Run `python -m src.s6 cpu` and `python -m src.s6 pilot`, check the pilot, then run `scripts\s6.cmd`. Fresh scores go to outputs/s6. Archive verification and aggregation always read results.
