import pandas as pd, matplotlib as mpl; mpl.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
B=Path(__file__).resolve().parent
T=B.parents[1]/'data/ts_search'
FIG=B/'rendered'
FIG.mkdir(exist_ok=True)
SD=B/'source_data'
R=SD
Z=T/'ZSM5'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica'],'font.size':9,'axes.linewidth':.7,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'pdf.fonttype':42})
a=pd.read_csv(T/'four-path-data/conventional_acquisitions.csv')
S=['C–C/Ni','Cu migration','C–H/NiCu','CH coupling/RhCu']; N=['(a) C–C coupling, Ni(111)','(b) Cu migration, Cu$_7$/Ni(111)','(c) C–H activation, NiCu','(d) CH + CH coupling, RhCu']
C=['#1f78b4','#d4691e','#1b9e77','#8a5fd0']
f,A=plt.subplots(2,2,figsize=(7.0,4.6),gridspec_kw=dict(hspace=.55,wspace=.25))
for ax,s,n,c in zip(A.flat,S,N,C):
    q=a[a.system==s].copy(); q['labels_after_query']=range(1,len(q)+1)
    ax.plot(q.labels_after_query,q.selected_image,'-',color=c,lw=.8,alpha=.35,zorder=1)
    u=q[q.criterion=='uncertainty']; b=q[q.criterion!='uncertainty']
    ax.scatter(u.labels_after_query,u.selected_image,s=46,facecolor='white',edgecolor=c,lw=1.4,zorder=3,label='max $u$ (exploration)')
    ax.scatter(b.labels_after_query,b.selected_image,s=60,marker='D',color=c,edgecolor='white',lw=.6,zorder=3,label='max $E+u$ (UCB)')
    ax.set_ylim(.4,7.6); ax.set_yticks(range(1,8)); ax.set_xlim(0,21); ax.set_xticks([1,5,10,15,20])
    ax.set_title(n,loc='left',fontsize=9.5,fontweight='bold'); ax.grid(axis='y',color='#e8e8e8',lw=.6); ax.set_axisbelow(True)
    ax.set_ylabel('Queried image'); ax.set_xlabel('DFT query after initialization')
h,l=A[0,0].get_legend_handles_labels(); f.legend(h,l,loc='upper center',ncol=2,bbox_to_anchor=(.5,1.03),fontsize=9)
f.savefig(FIG/'S_queries.png',dpi=400,bbox_inches='tight'); f.savefig(FIG/'S_queries.pdf',bbox_inches='tight')
