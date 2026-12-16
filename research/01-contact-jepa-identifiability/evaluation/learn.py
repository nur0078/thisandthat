"""Matched two-dimensional temporal objectives. No external model weights."""
import datetime, csv, hashlib, argparse
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from physics import write

URL='https://raw.githubusercontent.com/vega/vega-datasets/71e7f8636b2eb64a90ec8e5ccd609fa8ac81478d/data/seattle-weather.csv'
def weather():
    path=Path('seattle-weather.csv')
    if not path.exists():
        path.write_bytes(urlopen(URL,timeout=30).read())
    data=path.read_bytes().rstrip()+b'\n'
    assert hashlib.sha1(b'blob %d\0'%len(data)+data).hexdigest()=='0f38b53bdc1c42c5e5d484f33b9d4d7b229e0e59'
    rows=list(csv.DictReader(data.decode().splitlines()))
    assert len(rows)==1461
    for i,r in enumerate(rows):
        assert r['date']==str(datetime.date(2012,1,1)+datetime.timedelta(days=i))
    x=np.array([[float(r['temp_min']),float(r['temp_max'])] for r in rows])
    assert (x[:,0]<=x[:,1]).all()
    return x

def pairs(x):
    return np.stack([x[:-1],x[1:]],axis=1)

def simulate(rng,n,t=.1):
    x=rng.random((n,2))
    y=1-abs((x+np.sqrt(2*t)*rng.normal(size=x.shape))%2-1)
    return np.stack([np.sort(x),np.sort(y)],axis=1)

def sigreg(x,dirs):
    # Epps-Pulley statistic, 17 trapezoid knots, each view separately
    t=np.linspace(0,3,17)
    g=np.exp(-t*t/2)
    w=g*3/16
    w[[0,-1]]*=.5
    a=(x@dirs)[:,:,None]*t
    c,s=np.cos(a),np.sin(a)
    re,im=c.mean(0)-g,s.mean(0)
    loss=len(x)*((re**2+im**2)*w).sum(1).mean()
    grad=2*((c*im-s*re)@(w*t))@dirs.T/dirs.shape[1]
    return loss,grad

def objective(z,method,dirs,weight):
    a,b=z
    n,d=a.shape
    if method=='Barlow Twins':
        u=z-z.mean(1,keepdims=True)
        sd=np.sqrt((u*u).mean(1,keepdims=True)+1e-5)
        h=u/sd
        diff=h[0].T@h[1]/n-np.eye(d)
        penalty=np.where(np.eye(d),1.,weight)
        m=2*penalty*diff/n
        v=np.stack((h[1]@m.T,h[0]@m))
        return (penalty*diff**2).sum(),(v-v.mean(1,keepdims=True)-h*(v*h).mean(1,keepdims=True))/sd
    factor=(1-weight)/4 if method=='LeJEPA' else 25.
    loss=factor*((a-b)**2).mean()
    grad=2*factor*np.stack([a-b,b-a])/(n*d)
    for i,x in enumerate(z):
        if method=='LeJEPA':
            l,v=sigreg(x,dirs)
            loss+=weight*l/2
            grad[i]+=weight*v/2
        else:
            u=x-x.mean(0)
            cov=u.T@u/(n-1)
            sd=np.sqrt(cov.diagonal()+1e-4)
            off=cov-np.diag(cov.diagonal())
            loss+=12.5*np.maximum(1-sd,0).mean()+weight*(off**2).sum()/d
            grad[i]+=(-12.5*u*(sd<1)/sd+4*weight*u@off)/((n-1)*d)
    return loss,grad

CONFIG={'LeJEPA':[.005,.05,.5],'VICReg':[.1,1.,10.],'Barlow Twins':[.005,.05,.5]}
def directions(rng):
    v=rng.normal(size=(2,8))
    return v/np.linalg.norm(v,axis=0)

def test_gradients():
    rng=np.random.default_rng(42)
    z=rng.normal(size=(2,31,2))*.7
    dirs=directions(rng)
    for method,weights in CONFIG.items():
        f=lambda x:objective(x,method,dirs,weights[1])
        for _ in range(5):
            v=rng.normal(size=z.shape)
            fd=(f(z+1e-6*v)[0]-f(z-1e-6*v)[0])/2e-6
            np.testing.assert_allclose(fd,(v*f(z)[1]).sum(),rtol=1e-5,atol=1e-7)

def fit(train,seed,method,weight):
    rng=np.random.default_rng(seed)
    params=[rng.normal(size=(2,32))*.7,np.zeros(32),rng.normal(size=(32,2))/4,np.zeros(2)]
    m=[0]*4
    v=[0]*4
    for step in range(1,501):
        x=train[rng.integers(len(train),size=128)].transpose(1,0,2).reshape(-1,2)
        W,b,V,c=params
        h=np.tanh(x@W+b)
        loss,grad=objective((h@V+c).reshape(2,-1,2),method,directions(rng),weight)
        g=grad.reshape(-1,2)
        r=(g@V.T)*(1-h*h)
        for j,d in enumerate([x.T@r,r.sum(0),h.T@g,g.sum(0)]):
            m[j]=.9*m[j]+.1*d
            v[j]=.999*v[j]+.001*d*d
            params[j]-=.003*m[j]/(1-.9**step)/(np.sqrt(v[j]/(1-.999**step))+1e-8)
    return lambda x:np.tanh(x@W+b)@V+c

def match_batch(points, decoded):
    # Match the endpoint multiset without using the transition order.
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    x,index,inv,count=np.unique(points,axis=0,return_index=True,
                                return_inverse=True,return_counts=True)
    dest=np.empty_like(x)
    for k in np.unique(count):
        ids=np.where(count==k)[0]
        i,j=linear_sum_assignment(cdist(decoded[index[ids]],x[ids],'sqeuclidean'))
        dest[ids[i]]=x[ids[j]]
    out=dest[inv]
    key=lambda a:a[np.lexsort(a.T)]
    assert np.array_equal(key(points),key(out))
    return out

def metrics(train,test,encode,scale,block):
    # Fit a single scaled orthogonal alignment on training endpoints only.
    x=train.reshape(-1,2)
    z=encode(x)
    mean=z.mean(0)
    z=z-mean
    u,s,vt=np.linalg.svd(z.T@(x-x.mean(0)))
    A=(u@vt)*s.sum()/(z*z).sum()
    a=test.reshape(-1,2)
    h=encode(a)
    rec=(h-mean)@A+x.mean(0)
    r2=1-((rec-a)**2).sum()/((a-a.mean(0))**2).sum()
    eig=np.linalg.eigvalsh(np.cov(h.T))
    alignment=((h[::2]-h[1::2])**2).sum()/((h-h.mean(0))**2).sum()
    span_mae=scale*np.abs(np.diff(rec-a,axis=1)).mean()
    losses=[]
    size=block if len(a)>1024 else len(a)
    for j in range(0,len(a),size):
        raw=a[j:j+size]
        mapped=match_batch(raw,rec[j:j+size])
        losses.append([((b[::2]-b[1::2])**2).sum() for b in (raw,mapped)])
    base,matched=np.sum(losses,axis=0)
    return dict(similarity_r2=r2,normalized_loss=alignment,minor_share=eig[0]/eig.sum(),
                span_mae=span_mae,matched_gain_pct=100*(base-matched)/base)

def run(block=128):
    test_gradients()
    weather_data=weather()
    rows=[]
    for dataset in ['Particles','Seattle']:
        for seed in range(5):
            rng=np.random.default_rng(1900+seed)
            if dataset=='Seattle':
                train,test=pairs(weather_data[:1096]),pairs(weather_data[1096:])
            else:
                train,test=simulate(rng,8192),simulate(rng,16384)
            center=train.mean((0,1))
            scale=(train-center).std()
            train,test=(train-center)/scale,(test-center)/scale
            def record(method,weight,enc):
                rows.append(dict(dataset=dataset,seed=seed,method=method,weight=weight,
                                 **metrics(train,test,enc,scale,block)))
            record('Identity',0,lambda x:x)
            e,Q=np.linalg.eigh(np.cov(train.reshape(-1,2).T))
            record('Whitening',0,lambda x:(x@Q)/np.sqrt(e))
            for method,weights in CONFIG.items():
                for weight in weights:
                    record(method,weight,fit(train,seed,method,weight))
            print(dataset,seed,flush=True)
            write("learned" if block==128 else "sensitivity512",rows)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument("--block",type=int,choices=[128,512],default=128)
    run(parser.parse_args().block)
