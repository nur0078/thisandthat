"""Figures from the CSVs; no hand-entered scores."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from physics import field
from learn import weather

ink='#172C42'
teal='#00796D'
rust='#BC492C'
blue='#355FAD'
muted='#526678'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,
                     'axes.labelcolor':ink,'axes.titleweight':'bold','axes.titlepad':12,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#B9C7D0',
                     'xtick.color':muted,'ytick.color':muted,'xtick.major.size':0,'ytick.major.size':0,
                     'axes.axisbelow':True,'grid.color':'#DFE7EB'})
def canvas(title,note):
    f=plt.figure(figsize=(12,5.15))
    f.text(.055,.91,title,fontsize=19,weight='bold')
    f.text(.055,.84,note,fontsize=11.5,color=muted)
    return f
def save(f,name):
    f.savefig(name+'.png',dpi=155,facecolor='white')
    plt.close(f)

def physical():
    data=pd.read_csv('flow.csv')
    sel=data.query('nodes==88')
    d=sel.query('amplitude==0.001')
    assert (d.gain_pct>0).all() and len(d)==5
    f=canvas('A small distortion beats the true coordinates',
             'Two reflected particles   /   Same flow at five lags   /   Positive values mean lower squared alignment loss')
    ax=f.add_axes([.07,.19,.26,.53])
    ax.set_title('Where states move',loc='left')
    ax.plot([0,0,1,0],[0,1,1,0],color=ink,lw=1.2)
    x,y=np.meshgrid(np.arange(.025,1,.05),np.arange(.04,1,.065))
    z=np.stack([x,y],-1)[x<y]
    v=field(z)
    ax.quiver(*z.T,*v.T,angles='xy',scale_units='xy',scale=13,color=teal,width=.006,minlength=0)
    ax.set(xlim=(-.02,1.02),ylim=(-.02,1.02),xticks=[0,.5,1],yticks=[0,.5,1],
           xlabel='First position',ylabel='Second position')
    ax.text(.51,.23,'Arrows show\nscaled velocity',ha='center',fontsize=10,color=muted)
    ax=f.add_axes([.405,.19,.225,.53])
    ax.set_title('Gain at s = 0.001',loc='left')
    gain=d.gain_pct.values*1e4
    ax.barh(range(5),gain,color=teal,height=.56)
    ax.set(yticks=range(5),yticklabels=d.lag.astype(str),xlim=(0,13.8),xlabel='Parts per million',ylabel='Lag')
    ax.invert_yaxis()
    ax.grid(axis='x')
    for i,a in enumerate(gain):
        ax.text(a+.3,i,f'{a:.2f}',va='center',size=10)
    ax=f.add_axes([.709,.19,.255,.53])
    ax.set_title('When the sign flips',loc='left')
    ax.axhline(0,color=ink,lw=1)
    for t,c in zip([.01,.025,.1],[rust,blue,teal]):
        a=sel[(sel.lag==t)&(sel.amplitude.between(0,.006))].sort_values('amplitude')
        ax.plot(a.amplitude*1000,a.gain_pct*1e4,'o-',color=c,lw=2,ms=4)
        ax.text(6.15,a.gain_pct.iloc[-1]*1e4,f'{t:g}',color=c,va='center',weight='bold')
    ax.set(xlim=(-.2,7.9),ylim=(-54,55),xlabel='Flow time  s  (× 0.001)',ylabel='Gain (ppm)')
    ax.grid(axis='y')
    f.text(.055,.025,'Lag labels at right. The flow was chosen after exploration. Numerical integration uses 88 nodes per axis and 44 modes.',fontsize=10,color=muted)
    save(f,'geometry')

def wall():
    f=canvas('The wall derivative stays negative across 40 checks',
             'Each cell shows the signed curl at equally spaced starts (0, 1/n, …). Both panels use the same colour scale.')
    data=pd.read_csv('drift.csv')
    for j,title in enumerate(['No drift','Quadratic potential  V(x) = 8(x − 0.5)²']):
        ax=f.add_axes([.08+.48*j,.21,.39,.5])
        t=data.query('intervals==480 and kappa==@j*8').pivot(index='n',columns='lag',values='curl')
        ax.imshow(-t,cmap='BuGn',vmin=0,vmax=.2,aspect='auto')
        ax.set_title(title,loc='left')
        ax.set(xticks=range(5),xticklabels=t.columns,yticks=range(4),yticklabels=t.index,
               ylabel='Particles',xlabel='Time lag')
        for i,row in enumerate(t.values):
            for k,v in enumerate(row):
                ax.text(k,i,f'{v:.4f}',color='white' if v<-.121 else ink,ha='center',va='center',size=11)
    f.text(.055,.035,'Finite-volume calculation with 480 intervals. Darker cells are more negative. Grid refinements and a spectral check are in the CSVs.',size=10,color=muted)
    save(f,'wall-check')

def learned():
    data=pd.read_csv('learned.csv')
    assert len(data)==110 and np.isfinite(data.select_dtypes('number')).all().all()
    methods=['Identity','Whitening','LeJEPA','VICReg','Barlow Twins']
    weights=[0,0,.05,1,.005]
    ref=pd.concat([data[(data.method==m)&(data.weight==w)] for m,w in zip(methods,weights)])
    assert len(ref)==50
    stats=data.groupby(['dataset','method','weight']).agg({k:['mean','std'] for k in data.columns[4:]})
    stats.columns=['_'.join(t) for t in stats.columns]
    stats.to_csv('summary.csv',float_format='%.9g')
    f=canvas('Lower temporal loss can hide a loss of geometry',
             'Test results   /   Fixed reference settings   /   Five seeds per method   /   Dots show runs, bars show means')
    for j,(dataset,title) in enumerate([('Particles','Reflected particles'),('Seattle','Seattle daily temperatures')]):
        for k,(metric,col,label) in enumerate([('similarity_r2',teal,'Geometry R²  ↑'),('normalized_loss',blue,'Temporal loss  ↓')]):
            ax=f.add_axes([.147+.466*j+.183*k,.235,.144,.43])
            if not k:
                f.text(.147+.466*j,.723,title,weight='bold',fontsize=14)
            ax.set_title(label,loc='left',fontsize=11,pad=7)
            for i,m in enumerate(methods):
                a=ref[(ref.dataset==dataset)&(ref.method==m)][metric].values
                ax.barh(i,a.mean(),height=.48,color=col,alpha=.24)
                ax.scatter(a,i+np.linspace(-.13,.13,5),s=11,color=col)
                ax.text(1.04,i,f'{a.mean():.3f}',transform=ax.get_yaxis_transform(),ha='left',va='center',fontsize=9)
            ax.set(yticks=range(5),yticklabels=methods if not k else [],ylim=(4.5,-.5),
                   xlim=(0,1.04 if not k else (.9 if not j else .35)))
            ax.grid(axis='x')
    f.text(.055,.092,'Identity receives the true coordinates. R² uses a training-fitted similarity transform. Loss is normalized by endpoint variance.',size=10,color=muted)
    f.text(.055,.035,'These are matched objective adaptations on two-dimensional inputs. None of the training losses enforces the exact joint law.',size=10,color=muted)
    save(f,'benchmarks')
    f=canvas('How much of the daily temperature range survives?',
             'Seattle, 2015   /   Fit on 2012–14   /   Reconstruct the same day’s high minus low after similarity alignment')
    x=weather()[1096:]
    ax=f.add_axes([.07,.225,.445,.485])
    ax.fill_between(np.arange(len(x)),x[:,0],x[:,1],color='#99CFC2',alpha=.7)
    for i,c,label in [(1,rust,'High'),(0,blue,'Low')]:
        ax.plot(x[:,i],color=c,lw=.8,label=label)
    ax.set(xticks=[0,90,181,273],xticklabels=['Jan','Apr','Jul','Oct'],ylabel='Temperature (°C)',xlim=(0,364))
    ax.legend(frameon=False,ncol=2,loc='upper left')
    ax.grid(axis='y')
    ax.set_title('Observed daily extremes',loc='left')
    ax=f.add_axes([.665,.225,.275,.485])
    ax.set_title('Mean absolute range error',loc='left')
    for i,m in enumerate(methods):
        v=ref.query('dataset=="Seattle" and method==@m').span_mae
        ax.barh(i,v.mean(),color=teal,height=.5)
        ax.text(v.mean()+.07,i,f'{v.mean():.2f}°',va='center',size=10)
    ax.set(yticks=range(5),yticklabels=methods,ylim=(4.5,-.5),xlabel='Absolute error (°C)')
    ax.set_xlim(0,ax.get_xlim()[1]*1.2)
    ax.grid(axis='x')
    f.text(.055,.04,'Source: NOAA via Vega Datasets. Error counts adjacent-pair endpoints. This measures reconstruction, not next-day forecasting.',size=10,color=muted)
    save(f,'seattle')

if __name__=='__main__':
    physical()
    wall()
    learned()
