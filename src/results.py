"""Publish completed runs and verify or replay the published tables."""
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import tempfile
import sys
from pathlib import Path

WORK = Path("outputs")
RESULTS = Path("results")
# Each prefix identifies one schema. Keep scores as strings, including trailing zeros.
GROUPS = {
    "baseline/supervised": ("stages123/ml_", 10),
    "baseline/zero_shot": ("stages123/q_zero", 1),
    "baseline/four_shot": ("stages123/q_", 60),
    "missing_mechanisms/supervised": ("a2/ml_", 5),
    "missing_mechanisms/zero_shot": ("a2/q_zero", 1),
    "missing_mechanisms/four_shot": ("a2/q_", 30),
    "sample_efficiency/training_sizes": ("extensions/sizes_", 5),
    "interpretability/contributions_and_routing": ("extensions/mechanism_", 5),
    "ablation/anonymous_zero_shot": ("extensions/q_anonymous_0_", 1),
    "ablation/anonymous_four_shot": ("extensions/q_anonymous_4_", 30),
    "ablation/reversed_zero_shot": ("extensions/q_reversed_0_", 1),
    "ablation/reversed_four_shot": ("extensions/q_reversed_4_", 30),
    "ablation/two_shot": ("extensions/q_shots_2_", 30),
    "ablation/eight_shot": ("extensions/q_shots_8_", 30),
}
# Tables shared by multiple experiments stay together to preserve their comparison keys.
TABLES = {
    "stages123/complete": {
        "a1.csv": "metrics/missingness/A1_performance.csv",
        "a1_detail.csv": "metrics/missingness/A1_detail.csv",
        "robustness.csv": "metrics/missingness/A1_robustness.csv",
        "shift.csv": "metrics/distribution_shift/B1_B3_transfer.csv",
        "shift_detail.csv": "metrics/distribution_shift/B1_B3_detail.csv",
        "bootstrap.csv": "statistics/A1_bootstrap.csv",
        "bands.csv": "statistics/A1_bands.csv",
        "overview.png": "figures/missingness_and_transfer.png",
        "differences.png": "figures/paired_differences.png",
    },
    "a2/complete": {
        "metrics.csv": "metrics/missingness/A2_mechanisms.csv",
        "detail.csv": "metrics/missingness/A2_detail.csv",
        "mask_sd.csv": "metrics/missingness/A2_mask_sd.csv",
        "replicates.csv": "metrics/missingness/A2_replicates.csv",
        "robustness.csv": "metrics/missingness/A2_robustness.csv",
        "overview.png": "figures/missing_mechanisms.png",
    },
    "extensions/summary": {
        "a3_d1.csv": "metrics/sample_efficiency/A3_D1_performance.csv",
        "cpu_detail.csv": "metrics/sample_efficiency/A3_D1_detail.csv",
        "a3_differences.csv": "metrics/sample_efficiency/A3_differences.csv",
        "a4_cases.csv": "metrics/error_analysis/A4_cases.csv",
        "a4_counts.csv": "metrics/error_analysis/A4_counts.csv",
        "a4_pairs.csv": "metrics/error_analysis/A4_pairs.csv",
        "d2.csv": "metrics/interpretability/D2_mechanisms.csv",
        "d2_detail.csv": "metrics/interpretability/D2_detail.csv",
        "prompt_detail.csv": "metrics/ablation/C1_C3_detail.csv",
        "prompts.csv": "metrics/ablation/C1_C3_prompts.csv",
        "quality.csv": "metrics/ablation/C1_C3_quality.csv",
        "training.png": "figures/training_size.png",
        "prompts.png": "figures/prompt_ablations.png",
    },
}
INPUTS = {
    "stages123/inputs.csv": "metadata/masks/baseline.csv",
    "a2/inputs.csv": "metadata/masks/mechanisms.csv",
    "extensions/inputs.csv": "metadata/masks/extensions.csv",
    "stages123/plan.json": "metadata/splits/baseline.json",
    "a2/plan.json": "metadata/splits/mechanisms.json",
    "extensions/subsets.json": "metadata/splits/training_sizes.json",
    "extensions/examples.json": "metadata/prompts/examples.json",
    "a2/mask_audit.csv": "diagnostics/masks/by_record.csv",
    "a2/field_audit.csv": "diagnostics/masks/by_field.csv",
    "stages123/config.json": "metadata/config.json",
    "stages123/requirements.lock": "metadata/requirements.lock",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def merge(root, folder, prefix, count, sources):
    paths = sorted(WORK.glob(prefix+"*.csv"))
    if folder.endswith("/four_shot"):
        paths = [p for p in paths if p.stem!="q_zero"]
    if len(paths)!=count:
        raise ValueError(f"Expected {count} files for {folder}, found {len(paths)}")
    target = root/"predictions"/(folder+".csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w",newline="") as out:
        writer = csv.writer(out)
        for i,path in enumerate(paths):
            key = path.relative_to(WORK).as_posix()[:-4][len(prefix):]
            parts = key.split("_") if key not in ("","zero") else []
            tags = parts + [""]*(3-len(parts))
            with path.open(newline="") as f:
                reader = csv.reader(f)
                header = next(reader)
                if i==0:
                    columns = header
                    writer.writerow(["source","fold","configuration",*columns])
                if header!=columns:
                    raise ValueError(path)
                writer.writerows(tags+row for row in reader)
            with path.open("rb") as f:
                newline = "crlf" if f.readline().endswith(b"\r\n") else "lf"
            sources[path.relative_to(WORK).as_posix()] = {"sha256":digest(path),"newline":newline}


def publish():
    root = WORK/"published"
    root.mkdir(exist_ok=False)
    sources = {}
    for folder,(prefix,n) in GROUPS.items():
        merge(root,folder,prefix,n,sources)
    for src,dst in INPUTS.items():
        copy(WORK/src,root/dst)
    for stage,group in [("stages123","baseline"),("a2","mechanisms"),("extensions","extensions")]:
        for name in ("config.json","requirements.lock"):
            if (WORK/stage/name).read_text()!=(root/"metadata"/name).read_text():
                raise ValueError(f"Inconsistent {stage}/{name}")
        for path in (WORK/stage).glob("*.log"):
            copy(path,root/"logs"/group/path.name)
        for path in (WORK/stage).glob("search_*.json"):
            copy(path,root/"metadata/hyperparameters"/group/path.name)
    for pattern,folder in [("prompt_*.txt","metadata/prompts"),("pilot2_*.csv","diagnostics/benchmark")]:
        for path in (WORK/"extensions").glob(pattern):
            copy(path,root/folder/path.name)
    for path in (WORK/"pilot").glob("*"):
        if path.is_file() and path.name!="ml_initial.log":
            copy(path,root/"diagnostics/pilot"/path.name)
    for path in (WORK/"audit").glob("*.log"):
        copy(path,root/"diagnostics/audit"/path.name)
    for stage,files in TABLES.items():
        for src,dst in files.items():
            copy(WORK/stage/src,root/dst)
    hashes = {p.relative_to(root).as_posix():digest(p) for p in sorted(root.rglob("*")) if p.is_file()}
    (root/"manifest.json").write_text(json.dumps({"files":hashes,"shards":sources},indent=2)+"\n")
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        unpack(root,Path(tmp))
    print("Published",len(sources),"shards to",root)


def verify(root):
    manifest = json.loads((root/"manifest.json").read_text())
    for name,expected in manifest["files"].items():
        if digest(root/name)!=expected:
            raise ValueError(f"Checksum mismatch: {name}")
    print("Verified",len(manifest["files"]),"published files")
    return manifest["shards"]


def unpack(root, work):
    from contextlib import ExitStack
    expected = verify(root)
    for stage in ("stages123","a2","extensions"):
        (work/stage).mkdir(parents=True,exist_ok=False)
    for src,dst in INPUTS.items():
        copy(root/dst,work/src)
    for path in (root/"metadata/hyperparameters/baseline").glob("*.json"):
        copy(path,work/"stages123"/path.name)
    for folder,(prefix,_) in GROUPS.items():
        with (root/"predictions"/(folder+".csv")).open(newline="") as f, ExitStack() as files:
            reader = csv.reader(f)
            header = next(reader)[3:]
            writers = {}
            for source,fold,conf,*row in reader:
                suffix = "_".join(v for v in (source,fold,conf) if v)
                if not suffix and prefix.endswith("_"):
                    suffix = "zero"
                name = prefix+suffix+".csv"
                if name not in expected or "/" in suffix or "\\" in suffix:
                    raise ValueError(name)
                if name not in writers:
                    stream = files.enter_context((work/name).open("x",newline=""))
                    eol = "\r\n" if expected[name]["newline"]=="crlf" else "\n"
                    writers[name] = csv.writer(stream,lineterminator=eol)
                    writers[name].writerow(header)
                writers[name].writerow(row)
    for name,info in expected.items():
        if digest(work/name)!=info["sha256"]:
            raise ValueError(f"Prediction mismatch: {name}")
    print("Reconstructed",len(expected),"shards byte for byte")


def replay():
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        # Run in an isolated directory so existing training checkpoints remain untouched.
        root = Path(tmp)
        unpack(RESULTS,root/"outputs")
        copy(Path("data/raw/heart.zip"),root/"data/raw/heart.zip")
        shutil.copytree("src",root/"src")
        shutil.copytree("config",root/"config")
        for args in [["-c","from src import analysis; analysis.validate(); analysis.charts(analysis.evaluate())"],
                     ["-m","src.a2_summary"],["-m","src.extension_summary","cpu","errors","gpu"]]:
            subprocess.run([sys.executable,*args],cwd=root,check=True)
        for stage,files in TABLES.items():
            for src,dst in files.items():
                if src.endswith(".csv") and digest(root/"outputs"/stage/src)!=digest(RESULTS/dst):
                    raise ValueError(f"Recomputed table differs: {dst}")
    print("All published metric and statistical tables reproduced byte for byte")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["publish","verify","replay"])
    action = parser.parse_args().action
    WORK.mkdir(exist_ok=True)
    if action=="publish":
        publish()
    elif action=="verify":
        verify(RESULTS)
    else:
        replay()
