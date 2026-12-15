"""A3/D1/D2 and C1-C3. Row numbers refer to the locked A1 input table."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from data import cfg, fields, inputs, run, save, seed

dest = Path("results/extensions")
variants = {"anonymous":(0,4),"reversed":(0,4),"shots":(2,8)}
rates = [0,30,60,90]


def dataset():
    x,y,m,rows,plans = inputs()
    m = m[m.id.str.startswith("cleveland")]
    plans = {k:v for k,v in plans.items() if k.startswith("cleveland")}
    mapping = {i:k for k,v in plans.items() for i in v["test"]}
    m = m.assign(fold=m.id.map(mapping),y=y.loc[m.id].values)
    return x,y,m,rows,plans


def subsets(y,plan,fold):
    train = pd.Index(plan["train"])
    assert set(train).isdisjoint(plan["test"])
    for rep in range(5):
        rng = np.random.default_rng(seed(30,fold,rep))
        neg,pos = [rng.permutation(train[y.loc[train]==c]) for c in (0,1)]
        prev = set()
        for size in cfg["formal"]["sizes"][:-1]:
            n = round(size*len(pos)/len(train))
            ids = sorted([*pos[:n],*neg[:size-n]])
            assert len(set(ids))==size and prev < set(ids) <= set(train)
            yield rep,size,ids
            prev = set(ids)


def jobs(m,plans):
    for variant,counts in variants.items():
        selected = m[m.rate.isin(rates+([100] if variant=="reversed" else []))]
        for k in counts:
            if k==0:
                yield variant,k,"zero",[],selected.index
                continue
            for key,plan in plans.items():
                idx = selected.index[selected.fold==key]
                for j,group in enumerate(plan["examples8"]):
                    for d in (0,1):
                        ids = group[:k][::-1 if d else 1]
                        assert set(ids)<=set(plan["train"]) and len(set(ids))==k
                        yield variant,k,f"{key}_{2*j+d}",ids,idx


def prepare():
    dest.mkdir(parents=True,exist_ok=True)
    x,y,m,rows,plans = dataset()
    assert len(m)==14241 and m.fold.notna().all()
    sets = {key:list(subsets(y,p,i)) for i,(key,p) in enumerate(plans.items())}
    prompts = {f"{v}_{k}_{n}":ids for v,k,n,ids,_ in jobs(m,plans)}
    assert len(prompts)==122
    for ids in prompts.values():
        assert sum(y.loc[ids])==len(ids)//2
    files = {"subsets.json":json.dumps(sets),"examples.json":json.dumps(prompts),
             "inputs.csv":m.to_csv(index_label="row",lineterminator="\n")}
    for name in ("extensions.py","extensions.cmd","config.json","requirements.lock","data.py","ml.py","llm.py"):
        files[name] = Path(name).read_text()
    for name,text in files.items():
        path = dest/name
        if path.exists():
            assert path.read_text()==text,name
        else:
            path.write_text(text)
    print("validated 75 nested training subsets and 122 prompt configurations",time.ctime())


def prompt_batch(tok,x,y,ids,queries,variant):
    from llm import SYSTEM,record
    flip = variant=="reversed"
    system = SYSTEM.replace("0 = absent. 1 = present.","1 = absent. 0 = present.") if flip else SYSTEM
    def render(row):
        if variant!="anonymous":
            return record(row)
        return "\n".join(f"Feature_{j:02}: "+("Unknown" if pd.isna(v) else f"{v:g}")
                         for j,v in enumerate(row,1))
    messages = [{"role":"system","content":system}]
    for i in ids:
        messages.extend([{"role":"user","content":render(x.loc[i])},
                         {"role":"assistant","content":str(int(y[i]) ^ int(flip))}])
    result = []
    for _,row in queries.iterrows():
        content = render(row)
        assert content.count("Unknown")==row.isna().sum()
        text = tok.apply_chat_template(messages+[{"role":"user","content":content}],
             tokenize=False,add_generation_prompt=True,enable_thinking=False)
        result.append(text)
    return result


def gpu():
    from llm import AutoTokenizer, AutoModelForImageTextToText, score, torch, prompts
    x,y,m,rows,plans = dataset()
    tok = AutoTokenizer.from_pretrained(cfg["model"],local_files_only=True)
    tok.padding_side = "left"
    labels = [tok.encode(str(i),add_special_tokens=False)[0] for i in range(2)]
    assert labels==[15,16]
    model = AutoModelForImageTextToText.from_pretrained(
        cfg["model"],dtype=torch.bfloat16,device_map={"":"cuda:0"},local_files_only=True).eval()
    assert all(str(p.device)=="cuda:0" and p.dtype==torch.bfloat16 for p in model.parameters())
    print(torch.__version__,torch.cuda.get_device_name(),labels)
    # Confirm unchanged formatting against the original template on training records.
    plan = plans["cleveland_0"]
    examples = plan["examples8"][0]
    test = x.loc[[i for i in plan["train"] if i not in examples][:8]]
    for variant,counts in variants.items():
        for k in counts:
            texts = prompt_batch(tok,x,y,examples[:k],test,variant)
            if variant=="shots":
                assert texts==prompts(tok,x,y,examples[:k],test,labels)
            if variant=="anonymous":
                assert all("Age (" not in t and "Feature_10" in t for t in texts)
            if variant=="reversed":
                assert all("1 = absent. 0 = present." in t for t in texts)
            if k==2:
                for batch in [1,2]:
                    start = time.perf_counter()
                    vals = [r for i in range(0,8,batch) for r in score(model,tok,labels,texts[i:i+batch])]
                    d = np.array([v[2]-v[1] for v in vals])
                    if batch==1:
                        ref = d
                    print("2-shot pilot",batch,time.perf_counter()-start,torch.cuda.max_memory_allocated(),
                          "flips",sum((ref>=0)!=(d>=0)))
                    save(pd.DataFrame(vals,columns="tokens z0 z1 mass top".split()),dest/f"pilot2_{batch}.csv")
    for j,(variant,k,name,ids,idx) in enumerate(jobs(m,plans),1):
        tag = f"{variant}_{k}_{name}"
        path = dest/f"q_{tag}.csv"
        if path.exists():
            old = pd.read_csv(path)
            assert old.row.tolist()==list(idx) and old.notna().all().all()
            continue
        start = time.perf_counter()
        texts = prompt_batch(tok,x,y,ids,rows.loc[idx],variant)
        unique = list(dict.fromkeys(texts))
        if name in ("zero","cleveland_0_0"):
            (dest/f"prompt_{tag}.txt").write_text(texts[0],encoding="utf8")
        for t in unique:
            prefix = tok.encode(t,add_special_tokens=False)
            for i,label in enumerate(labels):
                assert tok.encode(t+str(i),add_special_tokens=False)==prefix+[label]
        batch = cfg["batch_four" if k else "batch_zero"]
        print(time.ctime(),j,"/122",tag,len(unique),flush=True)
        cache = {}
        for i in range(0,len(unique),batch):
            group = unique[i:i+batch]
            cache.update(zip(group,score(model,tok,labels,group)))
        frame = pd.DataFrame([cache[t] for t in texts],columns="tokens z0 z1 mass top".split())
        frame.insert(0,"row",idx)
        assert frame.notna().all().all()
        save(frame,path)
        print("saved",tag,len(idx),round(time.perf_counter()-start,1),
              torch.cuda.max_memory_allocated()//2**20,flush=True)
    print("GPU DONE",time.ctime())


def cpu_fold(key,plan):
    import ml
    from threadpoolctl import threadpool_limits
    x,y,m,rows,_ = dataset()
    idx = m.index[m.fold==key]
    test = rows.loc[idx]
    base = x.loc[m.loc[idx,"id"]].reset_index(drop=True)
    search = json.loads((run/f"search_{key}.json").read_text())
    ref = pd.read_csv(run/f"ml_{key}.csv",index_col="row").loc[idx]
    train = plan["train"]
    mech = {"row":idx}
    with threadpool_limits(limits=1):
        for name in ["LR","RF"]:
            model = ml.pipeline(name,0).set_params(**search[name]["selected"]).fit(x.loc[train],y.loc[train])
            np.testing.assert_allclose(model.predict_proba(test)[:,1],ref[name+"_0"],atol=1e-9,rtol=0)
            prep,est = model.steps[0][1],model.steps[1][1]
            a,b = prep.transform(base),prep.transform(test)
            sources = [next(c for c in fields if label.split("__")[1].split("_")[0]==c)
                       for label in prep.get_feature_names_out()]
            if name=="LR":
                terms = (b-a)*est.coef_[0]
                for c in fields:
                    mech[c] = terms[:,np.array(sources)==c].sum(axis=1)
                mech["delta_logit"] = est.decision_function(b)-est.decision_function(a)
                np.testing.assert_allclose(sum(mech[c] for c in fields),mech["delta_logit"],atol=1e-10)
            else:
                native = b.copy()
                native[test[sources].isna().to_numpy()] = np.nan
                leaves = est.apply(a)
                mech["rf_base"] = est.predict_proba(a)[:,1]
                mech["rf_imputed"] = est.predict_proba(b)[:,1]
                mech["rf_native"] = est.predict_proba(native)[:,1]
                mech["change_imputed"] = (leaves!=est.apply(b)).mean(axis=1)
                mech["change_native"] = (leaves!=est.apply(native)).mean(axis=1)
        save(pd.DataFrame(mech),dest/f"mechanism_{key}.csv")
        print("D1 D2 OK",key,flush=True)
        results, logs = {"row":idx},{}
        for rep,size,ids in json.loads((dest/"subsets.json").read_text())[key]:
            for name in ("LR","RF"):
                label = f"{name}_{size}_{rep}"
                models,logs[label] = ml.fit(name,x.loc[ids],y.loc[ids])
                results[label] = models[0].predict_proba(test)[:,1]
            print("A3 OK",key,rep,size,flush=True)
        (dest/f"search_{key}.json").write_text(json.dumps(logs,indent=2))
        save(pd.DataFrame(results),dest/f"sizes_{key}.csv")


def cpu():
    from joblib import Parallel, delayed
    Parallel(n_jobs=4)(delayed(cpu_fold)(k,p) for k,p in dataset()[-1].items())
    print("CPU DONE",time.ctime())


if __name__=="__main__":
    {"prepare":prepare,"cpu":cpu,"gpu":gpu}[sys.argv[1]]()
