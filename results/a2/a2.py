"""Run A2 using the frozen stage 1-3 modules and inputs."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data import cfg, fields, inputs, masks, run, save

dest = Path("results/a2")
kinds = ["MCAR", "MAR", "MNAR"]
rates = cfg["rates"][:-1]
reps = cfg["formal"]["repeats"]


def setup():
    x, y, old, before, plans = inputs()
    x = x.loc[x.index.str.startswith("cleveland")]
    plans = {k:v for k,v in plans.items() if k.startswith("cleveland")}
    assert len(x)==303 and sorted(i for v in plans.values() for i in v["test"])==sorted(x.index)
    for v in plans.values():
        assert set(v["train"])==set(x.index)-set(v["test"])
        for ex in v["examples8"]:
            assert set(ex)<=set(v["train"]) and y.loc[ex[:4]].tolist()==[0,1,0,1]
    return x,y.loc[x.index],old,before,plans


def prepare():
    dest.mkdir(parents=True,exist_ok=True)
    x,y,old,_,plans = setup()
    folds = {i:k for k,v in plans.items() for i in v["test"]}
    blocks, audit, by_field = [],[],[]
    scaled = x.copy()
    scaled["cp"] = x.cp.eq(4).astype(float)
    scaled["restecg"] = x.restecg.ne(0).astype(float)
    z = (scaled-scaled.mean())/scaled.std(ddof=0)
    for kind in kinds:
        for rep in range(reps):
            prev = np.zeros(x.shape,bool)
            for p,m in masks(x,kind,rep,rates):
                if p==0 and rep:
                    continue
                assert not m.age.any() and (m.to_numpy() | ~prev).all()
                assert m.sum().iloc[1:].eq(round(len(x)*p/100)).all()
                prev = m.to_numpy()
                bits = ["".join(map(str,r)) for r in prev.astype(int)]
                if kind=="MCAR":
                    a1 = old[(old.rate==p)&(old.rep==rep)].set_index("id").loc[x.index]
                    assert ["0"+s[1:] for s in a1.bits]==bits
                blocks.append(pd.DataFrame(dict(kind=kind,rate=p,rep=rep,id=x.index,
                                                fold=x.index.map(folds),y=y.values,bits=bits)))
                n = m.sum(axis=1)
                audit.append([kind,p,rep,n.mean()/9,n.mean()/10,n.std(),n.eq(9).mean(),
                              n[x.age<55].mean()/9,n[x.age>=55].mean()/9])
                if p:
                    for col in fields[1:]:
                        hidden = m[col]
                        by_field.append([kind,p,rep,col,hidden.sum(),z.loc[hidden,col].mean(),
                                         z.loc[~hidden,col].mean()])
    meta = pd.concat(blocks,ignore_index=True)
    assert len(meta)==41814 and not meta.duplicated(["kind","rate","rep","id"]).any()
    for name in ("data.py","ml.py","llm.py","analysis.py","a2.py","config.json","requirements.lock","a2.cmd"):
        freeze(name,Path(name).read_text())
    freeze("plan.json",json.dumps(plans,indent=2))
    freeze("inputs.csv",meta.to_csv(index=False,lineterminator="\n"))
    save(pd.DataFrame(audit,columns="kind rate rep eligible overall count_sd only_age under55 age55plus".split()),dest/"mask_audit.csv")
    save(pd.DataFrame(by_field,columns="kind rate rep field count hidden_z visible_z".split()),dest/"field_audit.csv")
    print("Validated A2",len(meta),"rows",time.ctime())


def freeze(name,text):
    file = dest/name
    if file.exists():
        assert file.read_text()==text, name
    else:
        file.write_text(text)


def dataset():
    x,y,old,before,plans = setup()
    meta = pd.read_csv(dest/"inputs.csv",dtype={"bits":str})
    hidden = np.array([list(v) for v in meta.bits])=="1"
    rows = x.loc[meta.id].reset_index(drop=True).mask(hidden)
    assert rows.age.notna().all()
    return x,y,old,before,plans,meta,rows


def train(key):
    from ml import pipeline
    x,y,old,_,plans,meta,rows = dataset()
    ids = plans[key]["train"]
    idx = meta.index[meta.fold==key]
    search = json.loads((run/f"search_{key}.json").read_text())
    ref = pd.read_csv(run/f"ml_{key}.csv",index_col="row")
    original = old.loc[ref.index]
    full = meta.loc[idx].query("rate==0").index
    lookup = original[original.rate==0].reset_index(names="row").set_index("id").loc[meta.loc[full,"id"],"row"]
    result = {"row":idx}
    for col in ref:
        name,init = col.split("_")
        model = pipeline(name,int(init)).set_params(**search[name]["selected"])
        model.fit(x.loc[ids],y.loc[ids])
        test = rows.loc[idx]
        score = model.decision_function(test) if name=="SVM" else model.predict_proba(test)[:,1]
        assert np.isfinite(score).all()
        np.testing.assert_allclose(score[idx.get_indexer(full)],ref.loc[lookup,col],atol=1e-9,rtol=0)
        result[col] = score
    save(pd.DataFrame(result),dest/f"ml_{key}.csv")
    print(key,"all 10 score columns match A1 baseline",flush=True)


def cpu():
    from joblib import Parallel, delayed
    Parallel(n_jobs=4)(delayed(train)(key) for key in setup()[-1])
    print("CPU DONE",time.ctime())


def gpu():
    import torch
    import transformers
    from llm import AutoModelForImageTextToText, AutoTokenizer, prompts, record, score
    x,y,old,before,plans,meta,rows = dataset()
    tok = AutoTokenizer.from_pretrained(cfg["model"],local_files_only=True)
    tok.padding_side = "left"
    labels = [tok.encode(str(i),add_special_tokens=False)[0] for i in range(2)]
    model = AutoModelForImageTextToText.from_pretrained(
        cfg["model"],dtype=torch.bfloat16,device_map={"":"cuda:0"},local_files_only=True).eval()
    assert all(str(p.device)=="cuda:0" and p.dtype==torch.bfloat16 for p in model.parameters())
    print(torch.__version__,transformers.__version__,torch.cuda.get_device_name(),labels)
    # Identical rendered records share a score only within the exact same prompt configuration.
    old_text = before.apply(record,axis=1)
    new_text = rows.apply(record,axis=1)
    jobs = [("zero",meta.index,[])]
    for key,plan in plans.items():
        for j,ex in enumerate(plan["examples8"]):
            for d in (0,1):
                jobs.append((f"{key}_{2*j+d}",meta.index[meta.fold==key],ex[:4][::-1 if d else 1]))
    for n,(name,idx,examples) in enumerate(jobs,1):
        path = dest/f"q_{name}.csv"
        if path.exists():
            prior = pd.read_csv(path)
            assert prior.row.tolist()==list(idx) and prior.notna().all().all()
            continue
        start = time.perf_counter()
        ref = pd.read_csv(run/path.name,index_col="row")
        cache = {old_text.at[i]:(i,*v) for i,v in zip(ref.index,ref.values)}
        keys = new_text.loc[idx]
        missing = keys[~keys.isin(cache)].drop_duplicates()
        print(time.ctime(),n,"/31",name,"new",len(missing),"of",len(idx),flush=True)
        batch = cfg["batch_four" if examples else "batch_zero"]
        for pos in range(0,len(missing),512):
            chunk = missing.iloc[pos:pos+512]
            texts = prompts(tok,x,y,examples,rows.loc[chunk.index],labels)
            for i in range(0,len(texts),batch):
                scores = score(model,tok,labels,texts[i:i+batch])
                for key,v in zip(chunk.iloc[i:i+batch],scores):
                    cache[key] = (-1,*v)
            print(name,pos+len(chunk),round(time.perf_counter()-start,1),flush=True)
        frame = pd.DataFrame([cache[s] for s in keys],columns=["a1_row",*ref.columns])
        frame.insert(0,"row",idx)
        assert frame.notna().all().all()
        assert frame.loc[meta.loc[idx,"rate"].to_numpy()==0,"a1_row"].ge(0).all()
        save(frame,path)
        print("saved",name,len(idx),round(time.perf_counter()-start,1),
              torch.cuda.max_memory_allocated()//2**20,flush=True)
    print("GPU DONE",time.ctime())


if __name__=="__main__":
    {"prepare":prepare,"cpu":cpu,"gpu":gpu}[sys.argv[1]]()
