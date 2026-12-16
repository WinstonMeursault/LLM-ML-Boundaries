"""Independent checks of staged or published C4 CSVs and resampling arrays."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score

root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
scores = pd.read_csv(root/"predictions/calibration/scores.csv", dtype={"bits":str})
fits = pd.read_csv(root/"metadata/calibration/fits.csv", converters={"threshold":float, "slope":float, "intercept":float})
paired = scores.dropna(subset=["dR"])
assert len(paired) == 36057 and len(scores) == 99687
assert scores.groupby("id").subfold.nunique().eq(1).all()
assert scores.loc[scores.rate == 100, "C"].eq(0).all()
np.testing.assert_array_equal(paired.L + paired.b, paired.z1_N - paired.z0_N)
np.testing.assert_array_equal(paired.b - paired.L, paired.z1_R - paired.z0_R)
np.testing.assert_array_equal(paired.h_L, paired.h_P)
np.testing.assert_allclose(paired.p_P, (expit(paired.N)+expit(-paired.dR))/2)

# Reconstruct the two supervised predictors from the held-out assignment.
keys = ["shots","fold","configuration","subfold"]
merged = scores.merge(fits,on=keys,how="left",validate="m:1")
np.testing.assert_allclose(merged.J, merged.N-merged.threshold, atol=1e-14)
np.testing.assert_allclose(merged.S, merged.N*merged.slope+merged.intercept, atol=1e-14)
assert (merged.slope > 0).all()
for key, g in merged[merged.rate == 0].groupby(keys[:3]):
    for k, test in g.groupby("subfold"):
        train = g[g.subfold != k]
        assert len(train) == test.n_fit.iloc[0] and len(test) == test.n_test.iloc[0]
        assert set(train.id).isdisjoint(test.id)
        pos, neg = train[train.y==1].N.to_numpy(), train[train.y==0].N.to_numpy()
        candidates = np.r_[train.N.unique(), np.inf, test.threshold.iloc[0]]
        j = (pos[:,None]>=candidates).mean(0) - (neg[:,None]>=candidates).mean(0)
        assert np.isclose(j[-1],j.max())
        error = expit(train.N*test.slope.iloc[0]+test.intercept.iloc[0])-train.y
        assert abs(error.sum()) < 1e-3
        grad = error @ train.N + test.slope.iloc[0]
        assert abs(grad) < 1e-3 or (test.slope.iloc[0] == 1e-6 and grad > 0)

stats = root/"statistics/calibration"
samples = np.load(stats/"patients.npz")
deltas = np.load(stats/"deltas.npz")
patients = scores.drop_duplicates("id").set_index("id").loc[samples["ids"]]
assert samples["counts"].shape == (5000,303)
for indices in patients.groupby(["fold","y"]).indices.values():
    assert (samples["counts"][:,indices].sum(1) == len(indices)).all()
# Explicitly repeat patients in two draws and compare sklearn AUC with the vectorized bootstrap.
for shot, rate, draw in [(0,0,0),(4,60,4999)]:
    count = pd.Series(samples["counts"][draw],index=patients.index)
    differences = []
    for _, g in paired[(paired.shots==shot)&(paired.rate==rate)].groupby(["fold","rep","configuration"]):
        rows = g.loc[g.index.repeat(g.id.map(count))]
        differences.append(roc_auc_score(rows.y,rows.L)-roc_auc_score(rows.y,rows.N))
    actual = deltas[f"s{shot}_r{rate}_L"][draw,list(deltas["columns"]).index("auc")]
    np.testing.assert_allclose(actual,np.mean(differences),atol=1e-12)
print("C4 sign, ties, calibration fits, paired counts and independent AUC checks passed")
