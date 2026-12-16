"""Chart the historical planning JSON without retraining the planner."""
import json
import numpy as np
from plots import canvas,save,teal,blue,muted

data=json.load(open('../experiments/results/tworoom_planning.json'))
assert data['decision_gate']['verdict']=='FAIL'
f=canvas('Two-room planning improved only in the pixel setting',
         'Archived experiment   /   Cross-room success   /   Points show five training seeds per setting')
ax=f.add_axes([.23,.22,.7,.51])
for m,col,offset,label in [('lewm',blue,-.16,'LeWorldModel adaptation'),('aijepa',teal,.16,'AI-JEPA')]:
    for i,k in enumerate(['state_allo','state_ego','pixel_ego']):
        x=100*np.array([r['planning']['cross_room']['success_rate'] for r in data['regimes'][k][m]['per_seed']])
        y=i+offset
        ax.barh(y,x.mean(),height=.27,color=col,alpha=.28)
        ax.scatter(x,y+np.linspace(-.08,.08,len(x)),s=28,color=col,label=label if i==0 else None)
        ax.text(97,y,f'{x.mean():.0f}%',ha='right',va='center',color=col,weight='bold')
ax.legend(ncol=2,frameon=False,loc='lower left',bbox_to_anchor=(0,1))
ax.set(yticks=range(3),yticklabels=['State • world frame','State • agent frame','Pixels • agent frame'],ylim=(2.55,-.55),xlim=(-2,101),xlabel='Cross-room success (%)')
ax.grid(axis='x')
f.text(.055,.04,'The original decision rule required improvement in both agent-frame settings. The state tie means that criterion failed.',color=muted,size=10)
save(f,'planning')
