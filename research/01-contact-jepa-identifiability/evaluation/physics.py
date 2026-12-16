"""Independent spectral evaluation on [0,1], generator Delta."""
import csv
import numpy as np
from numpy.polynomial.legendre import leggauss

LAGS = np.array([.01,.025,.05,.1,.2])
def gauss(n):
    x,w=leggauss(n)
    return (x+1)/2,w/2

def write(name, rows):
    with open(name+'.csv','w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def field(z):
    # Stream = -1000 exp(-24 x) [x (1-y) (y-x)]^2
    x,y=z.T
    b=x*(1-y)*(y-x)
    return -1000*np.exp(-24*x)[:,None]*b[:,None]*np.column_stack(
        (2*x*(1-2*y+x),24*b-2*(1-y)*(y-2*x)))

def flow(z,t,steps=32):
    dt=t/steps
    for _ in range(steps):
        a=field(z)
        b=field(z+dt*a/2)
        c=field(z+dt*b/2)
        d=field(z+dt*c)
        z=z+dt*(a+2*b+2*c+d)/6
    return z

def sweep(q,m,steps,amplitudes):
    u,w=gauss(q)
    x,y=np.meshgrid(u,u,indexing='ij')
    y=x+(1-x)*y
    z=np.column_stack([x.ravel(),y.ravel()])
    W=np.outer(w,w)*(1-x)
    k=np.arange(m)*np.pi
    basis=np.sqrt(2)*np.cos(u[:,None]*k)
    basis[:,0]=1
    B=np.sqrt(2)*np.cos(y[:,:,None]*k)
    B[:,:,0]=1
    decay=np.exp(-LAGS[:,None,None]*(k[:,None]**2+k**2))
    rows=[]
    for a in amplitudes:
        h=flow(z,a,steps) if a else z
        assert (h[:,0]>=0).all() and (h[:,1]<=1).all() and (h[:,0]<=h[:,1]).all()
        losses=np.zeros(len(LAGS))
        for v in h.T:
            # Symmetric extension of the sorted observable to the square.
            c=basis.T@np.einsum('ij,ijk->ik',W*v.reshape(q,q),B)
            c=c+c.T
            losses+=2*(2*W.ravel()@(v*v)-(decay*c**2).sum(axis=(1,2)))
        moments=np.array([2*W.ravel()@(h[:,0]**i*h[:,1]**(d-i))
                          for d in range(1,5) for i in range(d+1)])
        if a==0:
            reference=moments
            baseline=losses
        rms=np.sqrt(2*W.ravel()@((h-z)**2).sum(axis=1))
        for t,l,l0 in zip(LAGS,losses,baseline):
            rows.append(dict(nodes=q,modes=m,steps=steps,amplitude=a,lag=t,
                loss=l,identity=l0,gain_pct=100*(l0-l)/l0,rms_motion=rms,
                moment_error=max(abs(moments-reference))))
    return rows

def wall(q=160,m=48):
    # d/dx2 E[min] via product of survival functions, x1=0.
    u,w=gauss(q)
    k=np.arange(1,m+1)*np.pi
    rows=[]
    for n in [2,3,5,10]:
        start=np.arange(n)/n
        for t in LAGS:
            heat=2*np.exp(-k*k*t)*np.sin(u[:,None]*k)
            surv=1-u[:,None]-(heat/k)@np.cos(k[:,None]*start)
            d=heat@np.sin(k*start[1])
            val=w@(d*np.delete(surv,1,axis=1).prod(axis=1))
            rows.append(dict(n=n,lag=t,curl=-val))
    return rows

if __name__=='__main__':
    amps=[0.]+[i/1000 for i in range(-10,41) if i]
    rows=sweep(64,32,32,amps)
    check=sweep(88,44,64,amps)
    write('flow',rows+check)
    write('wall',wall())
    assert all(r['curl']<0 for r in wall())
    err=max(abs(a['loss']-b['loss']) for a,b in zip(rows,check))
    print('max loss difference',err,'moment error',max(r['moment_error'] for r in check))
    assert err<1e-8
    for a in amps:
        print(a,np.round([r['gain_pct'] for r in check if r['amplitude']==a],6))
