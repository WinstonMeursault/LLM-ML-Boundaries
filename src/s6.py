"""A5-S6. Extend each archived fold from 3 to 20 matched four-record groups."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

from .data import cfg, seed
from .limits import inputs, train

OUT = Path("outputs/s6")
RATES = [0,30,50,60,70,80,90]
COLS = ["tokens","z0","z1","mass","top"]


def design():
    x,y,m,rows,old = inputs()
    plans = json.loads(Path("results/metadata/splits/baseline.json").read_text())
    m = m[m.rate.isin(RATES)]
    assert len(m)==303*31
    groups = {}
    for f in range(5):
        pool = pd.Index(plans[f"cleveland_{f}"]["train"])
        assert set(pool).isdisjoint(m[m.fold==f].id)
        for j in range(20):
            rng = np.random.default_rng(seed(4,0,f,j))
            ids = np.array([rng.choice(pool[y.loc[pool]==c],4,replace=False) for c in (0,1)]).T.ravel()[:4].tolist()
            assert len(set(ids))==4 and y.loc[ids].tolist()==[0,1,0,1]
            if j<3:
                assert ids==old[(old.fold==f)&(old.group==j)].id.tolist()[:4]
            groups[f,j] = ids
        assert len({tuple(sorted(groups[f,j])) for j in range(20)})==20
    return x,y,m,rows.loc[m.index],groups


def prepare():
    from joblib import Parallel, delayed
    x,y,m,rows,groups = design()
    OUT.mkdir(parents=True,exist_ok=True)
    subset = pd.DataFrame([[f,j,seed(4,0,f,j),k,i,y[i]] for (f,j),ids in groups.items()
                           for k,i in enumerate(ids)],columns=["fold","group","seed","position","id","y"])
    subset.to_csv(OUT/"groups.csv",index=False)
    m.to_csv(OUT/"masks.csv")
    unique = sum(len(rows[m.fold==f].drop_duplicates()) for f in range(5))
    print("expected rows",len(m)*34,"unique inputs",unique*34)
    frames = Parallel(n_jobs=4)(delayed(train)(f,j,pd.DataFrame({"id":ids}),x,y,rows[m.fold==f],[4])
                                 for (f,j),ids in groups.items() if j>=3)
    cpu = pd.concat(frames,ignore_index=True)
    assert len(cpu)==len(m)*17 and not cpu.duplicated(["row","group"]).any()
    assert cpu.fold.eq(cpu.row.map(m.fold)).all() and cpu.notna().all().all()
    cpu.to_csv(OUT/"cpu.csv",index=False)
    print("CPU DONE",len(cpu))


def inference(pilot):
    from .llm import torch, transformers, AutoModelForImageTextToText, AutoTokenizer, prompts, score
    x,y,m,rows,groups = design()
    (OUT/"gpu").mkdir(parents=True,exist_ok=True)
    tok = AutoTokenizer.from_pretrained(cfg["model"], local_files_only=True)
    tok.padding_side = "left"
    labels = [tok.encode(str(i),add_special_tokens=False)[0] for i in range(2)]
    assert labels==[15,16] and cfg["batch_four"]==2
    model = AutoModelForImageTextToText.from_pretrained(
        cfg["model"],dtype=torch.bfloat16,device_map={"":"cuda:0"},local_files_only=True).eval()
    assert all(p.device==torch.device("cuda:0") and p.dtype==torch.bfloat16 for p in model.parameters())
    print(time.ctime(),torch.__version__,transformers.__version__,torch.cuda.get_device_name(),labels)
    if pilot:
        baseline = pd.read_csv("results/predictions/baseline/four_shot.csv")
        ref = baseline.query("source=='cleveland' and fold==0 and configuration==0").head(32)
        assert ref.row.tolist()==rows.index[m.fold==0][:32].tolist()
        pilot_rows = []
        for j,idx in [(0,ref.row),(3,rows.index[m.fold==0][:32]),(3,m.index[(m.fold==0)&(m.rate==90)][:32])]:
            texts = prompts(tok,x,y,groups[0,j],rows.loc[idx],labels)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            out = [p for i in range(0,len(texts),2) for p in score(model,tok,labels,texts[i:i+2])]
            elapsed = time.perf_counter()-start
            frame = pd.DataFrame(out,columns=COLS).assign(row=list(idx),group=j)
            print("pilot",j,"rate",m.loc[list(idx)[0],"rate"],"rows/s",len(idx)/elapsed,
                  "MiB allocated/reserved/free",torch.cuda.max_memory_allocated()//2**20,
                  torch.cuda.max_memory_reserved()//2**20,torch.cuda.mem_get_info()[0]//2**20)
            if j==0:
                np.testing.assert_array_equal(frame[COLS[:3]].to_numpy(),ref[COLS[:3]].to_numpy())
                print("Original token counts and logits reproduced")
            pilot_rows.append(frame)
        pd.concat(pilot_rows).to_csv(OUT/"pilot.csv",index=False)
        print("PILOT DONE")
        return

    assert (OUT/"pilot.csv").exists()
    recorded = pd.read_csv(OUT/"groups.csv")
    assert all(recorded[(recorded.fold==f)&(recorded.group==j)].id.tolist()==v for (f,j),v in groups.items())
    for j in range(3,20):
        for f in range(5):
            idx = m.index[m.fold==f]
            for direction in (0,1):
                tag = f"f{f}_g{j:02}_d{direction}"
                path = OUT/"gpu"/(tag+".csv")
                if path.exists():
                    prev = pd.read_csv(path)
                    assert prev.row.tolist()==idx.tolist() and np.isfinite(prev[COLS].to_numpy()).all()
                    continue
                start = time.perf_counter()
                ids = groups[f,j][::-1 if direction else 1]
                texts = prompts(tok,x,y,ids,rows.loc[idx],labels)
                unique = list(dict.fromkeys(texts))
                print(time.ctime(),"start",tag,len(idx),len(unique))
                cache = {}
                for k in range(0,len(unique),2):
                    batch = unique[k:k+2]
                    cache.update(zip(batch,score(model,tok,labels,batch)))
                    if len(cache)%256==0:
                        print(tag,len(cache),round(time.perf_counter()-start,2))
                frame = pd.DataFrame([cache[t] for t in texts],columns=COLS)
                frame.insert(0,"row",idx)
                assert frame.notna().all().all()
                frame.to_csv(path.with_suffix(".tmp"),index=False)
                path.with_suffix(".tmp").replace(path)
                print("saved",tag,len(idx),len(unique),round(time.perf_counter()-start,2),
                      torch.cuda.max_memory_allocated()//2**20)
    print("GPU DONE",time.ctime())


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in [["cpu"],["pilot"],["gpu"]]:
        raise SystemExit("python -m src.s6 cpu|pilot|gpu")
    if sys.argv[1]=="cpu":
        prepare()
    else:
        inference(sys.argv[1]=="pilot")
