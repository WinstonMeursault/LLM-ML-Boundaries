import csv
import time

import torch
import transformers
from transformers import AutoModelForImageTextToText, AutoTokenizer

from data import cfg, fields, masks, out, pilot

SYSTEM = """Classify whether coronary artery disease is present in the record.
0 = absent. 1 = present.
Unknown means the value is unavailable. It does not mean normal or negative.
Reply with exactly one digit, 0 or 1."""
NAMES = ["Age (years)", "Sex", "Chest pain type", "Resting blood pressure (mm Hg)",
         "Serum cholesterol (mg/dL)", "Fasting blood sugar above 120 mg/dL",
         "Resting ECG", "Maximum heart rate achieved (bpm)", "Exercise-induced angina",
         "ST depression induced by exercise relative to rest"]
CODES = {"sex": ["Female", "Male"], "fbs": ["No", "Yes"], "exang": ["No", "Yes"],
         "cp": [None, "Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"],
         "restecg": ["Normal", "ST-T wave abnormality", "Left ventricular hypertrophy"]}


def record(row):
    lines = []
    for name, key in zip(NAMES, fields):
        v = row[key]
        value = "Unknown" if v != v else CODES[key][int(v)] if key in CODES else f"{v:g}"
        lines.append(f"{name}: {value}")
    return "\n".join(lines)


def prompts(tok, x, y, examples, queries, labels):
    history = [{"role": "system", "content": SYSTEM}]
    for idx in examples:
        history.extend([{"role": "user", "content": record(x.loc[idx])},
                        {"role": "assistant", "content": str(y[idx])}])
    result = []
    for _, row in queries.iterrows():
        messages = history + [{"role": "user", "content": record(row)}]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
        ids = tok.encode(text, add_special_tokens=False)
        for i, label in enumerate(labels):
            assert tok.encode(text + str(i), add_special_tokens=False) == ids + [label]
        result.append(text)
    return result


@torch.inference_mode()
def score(model, tok, labels, texts):
    inputs = tok(texts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda:0")
    assert inputs.attention_mask[:, -1].all()
    logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    pair = logits[:, labels]
    mass = logits.softmax(-1)[:, labels].sum(1)
    result = torch.column_stack([inputs.attention_mask.sum(1), pair, mass, logits.argmax(1)])
    assert torch.isfinite(result).all()
    return result.cpu().tolist()


def benchmark():
    x, y, _, pool, query, examples = pilot()
    tok = AutoTokenizer.from_pretrained(cfg["model"], local_files_only=True)
    tok.padding_side = "left"
    labels = [tok.encode(str(i), add_special_tokens=False)[0] for i in range(2)]
    print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(), labels)
    start = time.perf_counter()
    model = AutoModelForImageTextToText.from_pretrained(
        cfg["model"], dtype=torch.bfloat16, device_map={"": "cuda:0"}, local_files_only=True).eval()
    print("load seconds", time.perf_counter()-start, "dtypes", {p.dtype for p in model.parameters()})
    assert all(str(p.device) == "cuda:0" for p in model.parameters())
    assert model.dtype == torch.bfloat16
    with (out/"scores.csv").open("w", newline="") as f, (out/"speed.csv").open("w", newline="") as g:
        pred, stats = csv.writer(f), csv.writer(g)
        pred.writerow("shots rate batch id y mask tokens z0 z1 mass top_id".split())
        stats.writerow("shots rate batch seconds rows_s alloc_MiB reserved_MiB free_MiB max_delta flips top_hits".split())
        for k in cfg["pilot_shots"]:
            for p, m in masks(x.loc[pool.union(query)], "A1", 0, cfg["pilot_rates"]):
                masked = x.loc[query].mask(m.loc[query])
                texts = prompts(tok, x, y, examples[:k], masked, labels)
                (out/f"prompt_{k}_{p}.txt").write_text(texts[0], encoding="utf8")
                for b in cfg["batches"]:
                    torch.cuda.empty_cache()
                    try:
                        score(model, tok, labels, texts[:b])
                        torch.cuda.reset_peak_memory_stats()
                        start = time.perf_counter()
                        rows = []
                        for i in range(0, len(texts), b):
                            rows.extend(score(model, tok, labels, texts[i:i+b]))
                        torch.cuda.synchronize()
                        elapsed = time.perf_counter()-start
                    except torch.cuda.OutOfMemoryError:
                        print("OOM", k, p, b)
                        break
                    d = torch.tensor([r[2]-r[1] for r in rows])
                    if b == 1:
                        ref = d
                    for idx, row in zip(query, rows):
                        mask = "".join(m.loc[idx].astype(int).astype(str))
                        pred.writerow([k,p,b,idx,y[idx],mask,*row])
                    mem = [n//2**20 for n in (torch.cuda.max_memory_allocated(),
                           torch.cuda.max_memory_reserved(), torch.cuda.mem_get_info()[0])]
                    line = [k,p,b,round(elapsed,3),round(len(rows)/elapsed,3),*mem,
                            float((d-ref).abs().max()),int(((d>=0)!=(ref>=0)).sum()),
                            sum(r[-1] in labels for r in rows)]
                    print(*line, flush=True)
                    stats.writerow(line)
                    f.flush()
                    g.flush()


if __name__ == "__main__":
    benchmark()


def formal():
    import pandas as pd
    from data import inputs, indices, run, save
    x,y,meta,rows,plans = inputs()
    tok = AutoTokenizer.from_pretrained(cfg["model"], local_files_only=True)
    tok.padding_side = "left"
    labels = [tok.encode(str(i), add_special_tokens=False)[0] for i in range(2)]
    model = AutoModelForImageTextToText.from_pretrained(
        cfg["model"], dtype=torch.bfloat16, device_map={"": "cuda:0"}, local_files_only=True).eval()
    assert all(str(p.device)=="cuda:0" and p.dtype==torch.bfloat16 for p in model.parameters())
    print(torch.__version__,transformers.__version__,torch.cuda.get_device_name(),labels)
    jobs = [("zero",meta.index,[])]
    for key,plan in plans.items():
        for j,ex in enumerate(plan["examples8"]):
            for direction in (0,1):
                jobs.append((f"{key}_{2*j+direction}",indices(meta,key,plan),
                             ex[:4][::-1 if direction else 1]))
    for n,(name,idx,examples) in enumerate(jobs):
        path = run/f"q_{name}.csv"
        if path.exists():
            old = pd.read_csv(path)
            assert old.row.tolist()==list(idx) and old.notna().all().all()
            continue
        start = time.perf_counter()
        batch = cfg["batch_four" if examples else "batch_zero"]
        texts = prompts(tok,x,y,examples,rows.loc[idx],labels)
        unique = list(dict.fromkeys(texts))
        print(time.ctime(),n+1,len(jobs),name,len(unique),flush=True)
        cache = {}
        for i in range(0,len(unique),batch):
            group = unique[i:i+batch]
            cache.update(zip(group,score(model,tok,labels,group)))
            if i and i%512==0:
                print(name,i,round(time.perf_counter()-start,1),flush=True)
        frame = pd.DataFrame([cache[t] for t in texts],columns="tokens z0 z1 mass top".split())
        frame.insert(0,"row",idx)
        assert frame.notna().all().all()
        save(frame,path)
        print("saved",name,len(idx),round(time.perf_counter()-start,1),
              torch.cuda.max_memory_allocated()//2**20,flush=True)
    print("GPU DONE")
