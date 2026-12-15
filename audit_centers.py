import hashlib
import sys
import zipfile
from pathlib import Path

import pandas as pd

path = Path(sys.argv[1])
assert hashlib.sha256(path.read_bytes()).hexdigest() == "b17cd273da9ce1caa4710fce80227ea454d4dbf9fcbc8e6a9121672751563adc"
cols = "age sex cp trestbps chol fbs restecg thalach exang oldpeak slope ca thal num".split()
features = cols[:10]
centers = []
with zipfile.ZipFile(path) as z:
    for site in ("cleveland", "hungarian"):
        df = pd.read_csv(z.open(f"processed.{site}.data"), names=cols, na_values="?")
        print(site, len(df), "exact duplicates beyond first", df.duplicated().sum())
        good = df[features].notna().all(axis=1) & df.trestbps.gt(0) & df.chol.gt(0)
        print("excluded", (~good).sum(), "positive excluded", (df.num.gt(0) & ~good).sum())
        x = df.loc[good]
        for c in features:
            s = x[c]
            print(c, s.value_counts().sort_index().to_dict() if s.nunique() < 10 else (s.min(),s.median(),s.max()))
        print("exact within complete", x.duplicated().sum(), "extra feature matches", x.duplicated(features).sum())
        print("conflicting keys", (x.assign(y=x.num.gt(0)).groupby(features).y.nunique()>1).sum())
        x = x.drop_duplicates()
        print("after exact dedup",len(x),x.num.gt(0).sum())
        centers.append(x[features])
print("cross-center matching pairs",len(centers[0].merge(centers[1],on=features)))
