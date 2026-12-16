"""Grid sensitivity for a smooth nonconstant potential. See README."""
import numpy as np
from scipy.linalg import eigh_tridiagonal
from physics import write,LAGS

def wall_grid(N,kappa):
    x=np.linspace(0,1,N+1)
    V=kappa*(x-.5)**2
    p=np.exp(-V)
    p[[0,-1]]*=.5
    p/=p.sum()
    # Reversible finite-volume approximation. End cells have half width.
    edge=N*N*np.exp(-.5*(V[:-1]+V[1:]))/(np.exp(-V).sum()-np.exp(-V[0]))
    diag=-(np.r_[edge,0]+np.r_[0,edge])/p
    e,U=eigh_tridiagonal(diag,edge/np.sqrt(p[1:]*p[:-1]))
    rows=[]
    for t in LAGS:
        P=((U*np.exp(e*t))@U.T)*np.sqrt(p[None,:]/p[:,None])
        assert np.max(abs(P.sum(1)-1))<1e-8 and P.min()>-1e-9
        for n in (2,3,5,10):
            a=np.arange(n)*N//n
            def minimum(j):
                b=a.copy()
                b[1]+=j
                return np.cumsum(P[b,1:][:,::-1],axis=1).prod(axis=0).sum()/N
            rows.append(dict(intervals=N,kappa=kappa,lag=t,n=n,
                             curl=-N*(minimum(1)-minimum(-1))/2))
    return rows

if __name__=='__main__':
    data=[r for N in (120,240,480) for k in (0,8) for r in wall_grid(N,k)]
    assert all(r['curl']<0 for r in data)
    write('drift',data)
