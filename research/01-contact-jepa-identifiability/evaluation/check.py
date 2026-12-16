"""Fail on missing runs, broken controls or loss of numerical convergence."""
from learn import weather,test_gradients,match_batch
import numpy as np
import pandas as pd

test_gradients()
x=weather()
match_batch(x,x[::-1])
s=pd.read_csv('learned.csv')
assert len(s)==110 and not s.isna().any().any()
assert s.groupby(['dataset','method','weight']).seed.apply(lambda x:sorted(x)==list(range(5))).all()
assert len(s.query('method=="Identity"'))==10
assert np.allclose(s.query('method=="Identity"').similarity_r2,1)
assert np.allclose(s.query('method=="Identity"').matched_gain_pct,0)
a=pd.read_csv('flow.csv').pivot(index=['amplitude','lag'],columns='nodes',values='loss')
assert a.shape==(255,2) and a.notna().all().all()
assert max(abs(a[64]-a[88]))<1e-12
assert (a.loc[.001]<a.loc[0.]).all().all()
assert (a.loc[.006]>a.loc[0.]).any().any()
d=pd.read_csv('drift.csv')
assert len(d)==120 and (d['curl']<0).all()
w=pd.read_csv('wall.csv').set_index(['n','lag'])['curl']
errors=[]
for n in [120,240,480]:
    approx=d.query('kappa==0 and intervals==@n').set_index(['n','lag'])['curl']
    assert len(approx)==20 and set(approx.index)==set(w.index)
    errors.append(abs(w-approx).max())
assert errors[0]>errors[1]>errors[2] and errors[2]<4e-6
print('Passed gradient, data, assignment, control, sign and refinement checks.')
