import pandas as pd, numpy as np, matplotlib as mpl; mpl.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from ase.io import read
B=Path(__file__).resolve().parent
T=B.parents[1]/'data/ts_search'
FIG=B/'rendered'
FIG.mkdir(exist_ok=True)
SD=B/'source_data'
R=SD
Z=T/'ZSM5'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica'],'font.size':9,'axes.linewidth':.7,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'pdf.fonttype':42})
KS,CL='#1f78b4','#d4691e'
e=pd.read_csv(Z/'energies.csv')
def coord(f):
    a=read(Z/f,':'); d=[0]
    for x,y in zip(a[:-1],a[1:]):
        v=y.positions-x.positions; c=x.cell; fr=np.linalg.solve(c.T,v.T).T; fr-=np.round(fr); d.append(d[-1]+np.linalg.norm(fr@c))
    return np.array(d)/d[-1]
xk=coord('KinetSight/ML-NEB.traj'); xm=coord('MLNEB2/ML-NEB.traj')
ek=e[e.method=='KinetSight'].relative_eV.values; em=e[e.method=='MLNEB2'].relative_eV.values
nk=len(read(Z/'KinetSight/training_set.traj',':')); nm=len(read(Z/'MLNEB2/evaluated_structures.traj',':'))
pd.DataFrame({'method':['KinetSight']*len(xk)+['Original ML-NEB']*len(xm),'reaction_coordinate':np.r_[xk,xm],'relative_energy_eV':np.r_[ek,em]}).to_csv(FIG/'zsm5_profiles.csv',index=False)
f,(a,b)=plt.subplots(1,2,figsize=(7.0,2.9),gridspec_kw=dict(width_ratios=[2.3,1],wspace=.35))
a.plot(xm,em,'--s',color=CL,ms=5,mec='white',mew=.6,lw=1.4,label=f'Original ML-NEB  {em.max():.2f} eV')
a.plot(xk,ek,'-o',color=KS,ms=6,mec='white',mew=.6,lw=1.8,label=f'KinetSight  {ek.max():.2f} eV')
a.set_xlabel('Projected reaction coordinate'); a.set_ylabel('Energy (eV)'); a.set_xlim(-.03,1.03); a.legend(loc='lower right',fontsize=8.5)
a.grid(color='#e8e8e8',lw=.6); a.set_axisbelow(True)
b.bar([0,1],[nk,nm],width=.6,color=[KS,CL],edgecolor='white')
for i,v in enumerate([nk,nm]): b.text(i,v+3,str(v),ha='center',va='bottom',fontsize=9)
b.set_xticks([0,1]); b.set_xticklabels(['KinetSight','Original\nML-NEB']); b.set_ylabel('DFT calls'); b.set_ylim(0,nm*1.15)
for ax,t in zip((a,b),'ab'): ax.text(-.02,1.04,t,transform=ax.transAxes,fontweight='bold',fontsize=11,ha='right',va='bottom')
f.savefig(FIG/'S_zsm5.png',dpi=400,bbox_inches='tight'); f.savefig(FIG/'S_zsm5.pdf',bbox_inches='tight')
print(nk,nm,ek.max(),em.max(),ek[-1])
