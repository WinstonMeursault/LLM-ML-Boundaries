import zipfile, hashlib, sys
import pandas as pd

path = sys.argv[1]
print(hashlib.sha256(open(path, 'rb').read()).hexdigest())
with zipfile.ZipFile(path) as z:
    print(z.read('WARNING').decode(errors='replace'))
    for name in z.namelist():
        if not name.startswith('processed.'):
            continue
        df = pd.read_csv(z.open(name), header=None, na_values='?')
        print(name, len(df), df[13].value_counts().to_dict(), 'duplicates', df.duplicated().sum())
        print('missing', df.isna().sum().tolist(), 'zero chol/bp', (df[[4,3]] == 0).sum().tolist())
        for k in [13,10,8]:
            x = df.iloc[:, :k].copy()
            x[[3,4]] = x[[3,4]].replace(0, float('nan'))
            y = df.loc[x.notna().all(axis=1),13]
            print(k, len(y), (y>0).sum())
