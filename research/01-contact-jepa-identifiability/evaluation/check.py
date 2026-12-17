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

limit = pd.read_csv('short_limit.csv')
assert list(limit.nodes) == [48, 72, 96]
assert np.allclose(limit.excess_ppm, 42.88, atol=.005, rtol=0)
short = pd.read_csv('short_lag.csv')
assert np.allclose(short.excess_ppm, 1e6*short.excess/short.identity)
ppm = short.pivot(index='lag', columns='grid', values='excess_ppm')
assert list(ppm.columns) == [384, 768, 1536]
assert list(ppm.index) == [1e-5, *a.loc[0.].index]
small = ppm.loc[1e-5].to_numpy()
assert (small > 0).all() and abs(small[2]-small[1]) < abs(small[1]-small[0])
moderate = ppm.drop(1e-5)
assert (moderate < 0).all().all()
reference = 1e6*(a.loc[.001, 88]/a.loc[0., 88]-1)
errors = moderate.sub(reference, axis=0).abs().max()
print('Maximum moderate-lag discrepancies (ppm)', errors.to_list())
assert errors[384] > errors[768] > errors[1536] and errors[1536] < .007
print('Passed gradient, data, assignment, control, sign and refinement checks.')
