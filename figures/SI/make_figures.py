"""Regenerates the data figures of the KinetSight Supporting Information."""
import pandas as pd, numpy as np, matplotlib as mpl, shutil, json
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, FixedLocator
from pathlib import Path
from ase.io import read
from ase.geometry import find_mic
B=Path(__file__).resolve().parent
T=B.parents[1]/'data/ts_search'
FIG=B/'rendered'
FIG.mkdir(exist_ok=True)
SD=B/'source_data'
R=SD
mpl.rcParams.update({'font.family':'Times New Roman','mathtext.fontset':'stix','font.size':8,'axes.linewidth':.7,
 'axes.spines.top':False,'axes.spines.right':False,'axes.titlesize':8.5,'axes.titleweight':'bold','legend.frameon':False,
 'pdf.fonttype':42,'xtick.major.width':.7,'ytick.major.width':.7,'axes.grid.axis':'y','axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':.6,'axes.axisbelow':True})
KS,CL,EW,CI='#1f78b4','#d4691e','#8a5fd0','#333333'; SYSC=['#1f78b4','#d4691e','#1b9e77','#8a5fd0']
SYS=['CH_diffusion','Cu_migration','Ni_coupling','RhCu-CH+CH-C2H2']; NAME=['C–C coupling, Ni(111)','Cu migration, Cu$_7$/Ni(111)','C–H activation, NiCu','CH + CH coupling, RhCu']
def save(f,n): f.savefig(FIG/f'{n}.png',dpi=600,bbox_inches='tight'); f.savefig(FIG/f'{n}.pdf',bbox_inches='tight'); plt.close(f)
def tag(ax,s,x=-.02,y=1.04): ax.text(x,y,s,transform=ax.transAxes,fontweight='bold',fontsize=10,ha='right',va='bottom')

b=pd.read_csv(T/'barriers.csv',dtype={'mesh':str}); b=b[b.status=='converged']
def pick(s,m,n,kind):
    q=b[(b.system==s)&(b.mesh==m)&(b.images==n)]
    if kind=='CL': q=q[q.method=='ML-NEB']
    if kind=='CI': q=q[q.method=='CI-NEB']
    if kind=='U': q=q[(q.method=='KinetSight')&(q.series=='Young')]
    if kind=='EW': q=q[(q.method=='KinetSight')&(q.series=='EW 10x')]
    assert len(q)<=1,(s,m,n,kind); return float(q.Ea_eV.iloc[0]) if len(q) else np.nan
ST={'CI':dict(color=CI,marker='D',label='CI-NEB'),'U':dict(color=KS,marker='o',label='KinetSight, uniform springs'),'EW':dict(color=EW,marker='^',label='KinetSight, EW springs (10×)'),'CL':dict(color=CL,marker='s',label='CatLearn ML-NEB')}
MESH=['111','331','771','991']; IM=[7,9,15,23]; rows=[]
# ---- barriers
f,A=plt.subplots(3,4,figsize=(7.2,6.0),gridspec_kw=dict(hspace=.62,wspace=.45))
for j,s in enumerate(SYS):
    for k in ['CI','U','EW','CL']:
        o={'CI':0,'U':-.12,'EW':.12,'CL':0}[k]
        y=[pick(s,m,9,k) for m in MESH]; z=[pick(s,'111',n,k) for n in IM]; c=np.array([pick(s,'111',n,'CI') for n in IM])
        kw=dict(ms=4.5,lw=1.2,mec='white',mew=.5,**ST[k])
        A[0,j].plot(range(4),y,**kw); A[1,j].plot(range(4),z,**kw)
        if k!='CI': A[2,j].plot(range(4),1000*(np.array(z)-c),**kw)
        for m,v in zip(MESH,y):
            if k!='CI' or m=='111': rows.append([s,m,9,ST[k]['label'],v])
        for n,v in zip(IM,z):
            if n!=9: rows.append([s,'111',n,ST[k]['label'],v])
    A[2,j].axhline(0,color=CI,lw=.9)
    A[0,j].set_title(NAME[j].replace(', ',',\n')); 
    for i in (0,1,2): A[i,j].set_xticks(range(4)); A[i,j].set_xlim(-.35,3.35); A[i,j].margins(y=.15)
    A[0,j].set_xticklabels(['1×1','3×3','7×7','9×9']); A[0,j].set_xlabel('k-point mesh (×1)')
    for i in (1,2): A[i,j].set_xticklabels(IM); A[i,j].set_xlabel('Number of images')
for i,t in enumerate(['$E_a$ (eV)','$E_a$ (eV)','$E_a-E_a$(CI-NEB) (meV)']): A[i,0].set_ylabel(t); tag(A[i,0],'abc'[i],-.32)
h,l=A[0,0].get_legend_handles_labels(); f.legend(h,l,loc='lower center',ncol=4,bbox_to_anchor=(.5,-.0),fontsize=7.5,columnspacing=1.2,handletextpad=.4)
save(f,'S_barrier_sweeps'); pd.DataFrame(rows,columns=['system','mesh','images','method','Ea_eV']).to_csv(FIG/'barrier_sweeps.csv',index=False)

# ---- peak decomposition
p=pd.read_csv(T/'four-path-data/peak_checks.csv'); ss=list(dict.fromkeys(p.system))
f,A=plt.subplots(1,2,figsize=(7.0,2.5),sharey=True,gridspec_kw=dict(wspace=.1))
for ax,m,t in zip(A,['KinetSight','ML-NEB'],'ab'):
    for j,s in enumerate(ss):
        d=p[(p.system==s)&(p.method=='Direct CI-NEB')].iloc[0]; q=p[(p.system==s)&(p.method==m)].iloc[0]
        v=[1000*(q.band_barrier_eV-q.target_at_peak_eV),1000*(q.target_at_peak_eV-d.band_barrier_eV),1000*(q.band_barrier_eV-d.band_barrier_eV)]
        for x,dy,c,mk,l in zip(v,[-.22,0,.22],[KS,CL,CI],'osD',['Surrogate error at its own peak','DFT energy of that peak relative to CI-NEB','Total barrier error']):
            ax.plot([0,x],[j+dy]*2,color=c,lw=1.2); ax.plot(x,j+dy,mk,color=c,ms=5,mec='white',mew=.5,label=l if j==0 else None)
    ax.axvline(0,color='#999',lw=.8); ax.set_yticks(range(4)); ax.set_yticklabels([n.replace(', ',',\n') for n in NAME]); ax.set_title({'ML-NEB':'CatLearn'}.get(m,m)); ax.set_xlabel('Energy difference (meV)'); ax.grid(axis='x',color='#e6e6e6'); ax.grid(axis='y',visible=False); tag(ax,t)
A[0].invert_yaxis()
h,l=A[0].get_legend_handles_labels(); f.legend(h,l,loc='lower center',ncol=3,bbox_to_anchor=(.5,-.17),fontsize=7.5); save(f,'S_peak_decomposition')

# ---- histories
tr=pd.read_csv(T/'four-path-data/direct_band_trace.csv'); ac=pd.read_csv(T/'four-path-data/conventional_acquisitions.csv')
f,A=plt.subplots(1,3,figsize=(7.2,2.5),gridspec_kw=dict(wspace=.42))
for j,s in enumerate(ss):
    d=tr[tr.system==s]; A[0].plot(d.reported_band_evaluation,d.band_fmax_eVA,color=SYSC[j],lw=1); A[0].plot(d.reported_band_evaluation.iloc[-1],d.band_fmax_eVA.iloc[-1],'o',color=SYSC[j],ms=4)
    q=ac[ac.system==s]; kw=dict(color=SYSC[j],marker='osD^'[j],ms=3.6,lw=1.1,mec='white',mew=.4)
    A[1].plot(q.labels_after_query,q.max_path_score_eV,label=NAME[j],**kw); A[2].plot(q.labels_after_query,q.target_fmax_eVA,**kw)
for ax,t,x,y,ti in zip(A,'abc',['CI-NEB band evaluations','DFT-labelled structures','DFT-labelled structures'],['Band $f_{max}$ (eV Å$^{-1}$)','Maximum path $u$ (eV)','DFT $f_{max}$, queried image (eV Å$^{-1}$)'],['Direct CI-NEB','KinetSight uncertainty','KinetSight DFT force']):
    ax.set_yscale('log'); ax.axhline(.05,color='#444',ls='--',lw=.9); ax.set_xlabel(x); ax.set_ylabel(y); ax.set_title(ti); tag(ax,t,-.14)
h,l=A[1].get_legend_handles_labels(); f.legend(h,l,loc='lower center',ncol=4,bbox_to_anchor=(.5,-.17),fontsize=7.5,columnspacing=1.2); save(f,'S_convergence_histories')

# ---- NiCu rounds
n=pd.read_csv(T/'nicu-acquisition-history.csv'); c=pd.read_csv(T/'nicu-candidate-scores.csv')
M=c.pivot(index='image',columns='round',values='uncertainty_eV').sort_index()*1000; rd=list(M.columns)
f=plt.figure(figsize=(6.6,5.4)); g=f.add_gridspec(3,2,width_ratios=[1,.02],height_ratios=[1.5,1,1],hspace=.42,wspace=.03); a=f.add_subplot(g[0,0])
im=a.pcolormesh(np.arange(rd[0]-.5,rd[-1]+1),np.arange(.5,8),M.values,cmap='Blues',vmin=0,vmax=250); a.grid(False)
a.plot(n['round'],n.ucb_image,'x',color=CL,ms=6,mew=1.6,label='Highest $E+u$'); a.plot(n['round'],n.dft_image,'o',mfc='none',mec='white',ms=10.5,mew=3); a.plot(n['round'],n.dft_image,'o',mfc='none',mec='k',ms=10,mew=1.3,label='DFT query')
a.set_yticks(range(1,8)); a.set_ylabel('Interior image'); a.legend(loc='lower right',bbox_to_anchor=(1,1),ncol=2); cb=f.colorbar(im,cax=f.add_subplot(g[0,1])); cb.set_label('$u$ (meV)'); cb.outline.set_visible(False)
a2=f.add_subplot(g[1,0],sharex=a); a2.plot(n['round'],n.query_C_H_A,'o-',color=KS,label='C–H',ms=4.5,lw=1.2); a2.plot(n['round'],n.query_O_H_A,'s--',color=CL,label='O–H',ms=4.5,lw=1.2); a2.set_ylabel('Distance (Å)'); a2.legend(ncol=2,loc='lower right',bbox_to_anchor=(1,.95))
a3=f.add_subplot(g[2,0],sharex=a); a3.semilogy(n['round'],n.query_true_fmax_eV_per_A,'o-',color=CI,ms=4.5,lw=1.2); a3.axhline(.05,color='#444',ls='--',lw=.9); a3.text(2,.053,'0.05 eV Å$^{-1}$',fontsize=7,va='bottom'); a3.set_ylabel('DFT $f_{max}$ (eV Å$^{-1}$)'); a3.set_xlabel('BO round'); a3.set_xticks(rd)
for ax,t in zip((a,a2,a3),'abc'): tag(ax,t,-.07)
save(f,'S_nicu_rounds')

# ---- DFT and MLP calls
d=pd.read_csv(R/'figures/dft_call_benchmarks/ci_ew10x_ew3x_calls_source.csv'); d['value']=d.value.astype(str)
cs=['C-C coupling','Cu migration','NiCu CH activation','RhCu coupling']; se=[('KinetSight','Uniform',KS,'o'),('EW-CI-NEB (3×)','EW 3×','#1b9e77','s'),('EW-CI-NEB (10×)','EW 10×',EW,'^')]
def call(cn,m,g,v):
    if cn=='NiCu CH activation' and m=='KinetSight' and g=='images' and v in('7','23'): return {'7':30,'23':29}[v],'finished'  # converged continuations 157391/157392
    q=d[(d.case==cn)&(d.method==m)&(d.group==g)&(d.value==v)].iloc[0]
    if cn=='RhCu coupling' and m=='EW-CI-NEB (10×)' and g=='images' and v=='7': return 81,'finished'
    return q.dft_calls,q.status
out=[]
f,A=plt.subplots(2,4,figsize=(7.2,3.9),gridspec_kw=dict(hspace=.6,wspace=.35))
for j,cn in enumerate(cs):
    for i,(g_,vs) in enumerate([('kpoints',MESH),('images',[str(x) for x in IM])]):
        ax=A[i,j]
        for (m,l,col,mk),dx in zip(se,[-.14,0,.14]):
            y=[]
            for v in vs:
                q,st=call(cn,m,g_,v); ok=st=='finished'; y.append(q if ok else np.nan); out.append([cn,g_,v,l,q if ok else '',st])
            ax.plot(np.arange(4)+dx,y,color=col,marker=mk,ms=4.5,lw=1.1,mec='white',mew=.4,label=l)
        ax.set_xticks(range(4)); ax.set_xticklabels(['1×1','3×3','7×7','9×9'] if i==0 else vs); ax.set_xlabel('k-point mesh (×1)' if i==0 else 'Number of images'); ax.margins(y=.12); ax.set_ylim(0)
        if cn=='Cu migration': ax.set_ylim(0,10)
    A[0,j].set_title(NAME[j].replace(', ',',\n'))
for i in (0,1): A[i,0].set_ylabel('DFT calls'); tag(A[i,0],'ab'[i],-.25)
h,l=A[0,0].get_legend_handles_labels(); f.legend(h,l,loc='lower center',ncol=3,bbox_to_anchor=(.5,-.07)); save(f,'S_dft_calls')
pd.DataFrame(out,columns=['system','sweep','value','series','dft_calls','status']).to_csv(FIG/'kinetsight_dft_calls.csv',index=False)

# ---- RhCu CI-NEB images
q=pd.read_csv(R/'figures/rhcu_cineb_image_convergence_20261108/rhcu_cineb_profiles.csv')
f,ax=plt.subplots(figsize=(3.7,2.6))
for (nn,dd),c_,mk in zip(q.groupby('n_images'),[KS,CL,'#1b9e77'],'os^'): ax.plot(dd.reaction_coordinate,dd.relative_energy_eV,color=c_,marker=mk,ms=4,lw=1.1,mec='white',mew=.4,label=f'{nn} images')
ax.set_xlabel('Normalised path length'); ax.set_ylabel('Relative energy (eV)'); ax.legend(); save(f,'S_rhcu_cineb_images')

# ---- spring
q=pd.read_csv(R/'figures/rhcu_spring_range_ablation_si/source_data.csv'); lab=['1×','2×','3×','5×','10×']
f,A=plt.subplots(1,3,figsize=(7.0,2.2),gridspec_kw=dict(wspace=.42))
A[0].set_ylim(0,90); A[0].bar(range(5),q.dft_training_structures,color=KS,width=.65); [A[0].text(i,v+1.5,v,ha='center',fontsize=7.5) for i,v in enumerate(q.dft_training_structures)]
A[1].plot(range(5),q.barrier_ev,'o-',color=KS,ms=5); A[1].axhline(0.528876,color=CI,ls='--',lw=.9); A[1].text(0,.583,'Dashed: CI-NEB,\n7 images',fontsize=7)
A[2].plot(range(5),q.final_fmax_ev_per_a,'o-',color=KS,ms=5); A[2].axhline(.05,color='#444',ls='--',lw=.9); A[2].set_ylim(0,.056)
for ax,t,y in zip(A,'abc',['DFT-labelled structures','$E_a$ (eV)','Final DFT $f_{max}$ (eV Å$^{-1}$)']): ax.set_xticks(range(5)); ax.set_xticklabels(lab); ax.set_xlabel('$k_{max}/k_{min}$'); ax.set_ylabel(y); tag(ax,t,-.16)
save(f,'S_spring_ablation')

# ---- charge density
f,A=plt.subplots(1,2,figsize=(7.0,2.5),gridspec_kw=dict(wspace=.3,width_ratios=[1,2.2]))
t=pd.read_csv(R/'figures/charge_density_reuse_si/cu_migration_job_times.csv').groupby('initial_charge_density').wall_time_s.sum()/3600
A[0].bar([0,1],t.values,color=['#a9a9a9',KS],width=.6); [A[0].text(i,v+1,f'{v:.1f}',ha='center') for i,v in enumerate(t.values)]; A[0].set_xticks([0,1]); A[0].set_xticklabels(['Off','On']); A[0].set_xlabel('Charge-density reuse'); A[0].set_ylabel('Wall time (h)'); A[0].set_title('Cu migration, 4×5×1'); A[0].set_ylim(0,66)
q=pd.read_csv(R/'benchmarks/arc_charge_reuse_ci_111_9/paired_times.csv'); x=np.arange(4)
A[1].bar(x-.19,q.off_scf_steps/q.off_dft_calls,.35,color='#a9a9a9',label='Reuse off'); A[1].bar(x+.19,q.on_scf_steps/q.on_dft_calls,.35,color=KS,label='Reuse on')
for i,r in q.iterrows(): A[1].text(i-.19,r.off_scf_steps/r.off_dft_calls+1.5,f'{r.off_scf_steps/r.off_dft_calls:.0f}',ha='center',fontsize=7.5); A[1].text(i+.19,r.on_scf_steps/r.on_dft_calls+1.5,f'{r.on_scf_steps/r.on_dft_calls:.0f}',ha='center',fontsize=7.5)
A[1].set_xticks(x); A[1].set_xticklabels([z.replace(', ',',\n') for z in NAME],fontsize=6.8); A[1].set_ylabel('SCF steps per DFT call'); A[1].set_title('Paired runs, Γ point'); A[1].legend()
tag(A[0],'a',-.14); tag(A[1],'b',-.07); save(f,'S_charge_density'); q.to_csv(FIG/'charge_density_paired_runs.csv',index=False)

# ---- k mesh relaxations
k=pd.read_csv(R/'figures/convergence_status_20261103/rhcu_saa_kpoint_source.csv'); me=['1x1x1','3x3x1','7x7x1','9x9x1']
f,A=plt.subplots(2,2,figsize=(6.4,3.9),gridspec_kw=dict(hspace=.45,wspace=.28,height_ratios=[1.4,1]),sharex=True)
for j,(st,ti) in enumerate([('Original','Original start'),('MACE-preoptimized','MACE-preoptimised start')]):
    g=lambda m,c_: np.array([k[(k.k_mesh==x)&(k.start==st)&(k.method==m)][c_].iloc[0] for x in me])
    for m,dx,c_,l in [('VASP-CG',-.19,'#a9a9a9','VASP-CG'),('MLP-GP CG',.19,KS,'MLP–GP CG')]:
        v=g(m,'dft_calls'); A[0,j].bar(np.arange(4)+dx,v,.35,color=c_,label=l); [A[0,j].text(i+dx,z+3,z,ha='center',fontsize=7) for i,z in enumerate(v)]
    dE=1000*(g('MLP-GP CG','final_energy_ev')-g('VASP-CG','final_energy_ev')).astype(float); A[1,j].bar(range(4),dE,.4,color=KS); [A[1,j].text(i,z+8,f'{z:.1f}',ha='center',fontsize=7) for i,z in enumerate(dE)]; print(ti,dE)
    A[0,j].set_title(ti); A[1,j].set_ylim(0,370); A[1,j].set_xticks(range(4)); A[1,j].set_xticklabels(['1×1×1','3×3×1','7×7×1','9×9×1']); A[1,j].set_xlabel('k-point mesh'); tag(A[0,j],'ab'[j],-.08); tag(A[1,j],'cd'[j],-.08)
A[0,0].set_ylabel('DFT force evaluations'); A[1,0].set_ylabel('$E$(MLP–GP) − $E$(VASP)\n(meV)'); A[0,1].legend(); save(f,'S_relax_kmesh')
# ---- rollback schematic (illustrative)
x=np.linspace(0,1,9); e0=np.exp(-((x-.5)/.2)**2)*.8+.02*np.cos(6*x); e1=np.exp(-((x-.55)/.19)**2)*.93+.02*np.cos(6*x)
u0=np.array([0,.06,.10,.14,.16,.15,.11,.07,0]); u1=np.array([0,.07,.12,.17,.21,.31,.16,.08,0])
f,A=plt.subplots(2,3,figsize=(7.0,2.9),sharex=True,gridspec_kw=dict(height_ratios=[1.7,1],hspace=.18,wspace=.22))
for j,(t,ti) in enumerate(zip('abc',['Save the band','Take one trial step','Restore the band'])):
    a,c=A[0,j],A[1,j]
    if j!=1: a.plot(x,e0,'o-',color=KS,ms=4.5,lw=1.3,label='Saved band')
    else: a.plot(x,e0,'o-',color=KS,alpha=.35,ms=4.5,lw=1.3)
    if j: a.plot(x,e1,'s--',color=CL,ms=4.5,lw=1.3,alpha=1 if j==1 else .3,label='Trial band' if j==1 else None)
    uu=u1 if j==1 else u0; c.bar(x[1:-1],uu[1:-1],.07,color=[CL if v>=.25 else '#a9a9a9' for v in uu[1:-1]]); c.axhline(.25,color='#444',ls='--',lw=.9)
    a.set_title(ti); a.set_ylim(-.08,1.12); c.set_ylim(0,.36); c.set_xlabel('Path coordinate'); tag(a,t,-.03)
    if j: a.set_yticklabels([]); c.set_yticklabels([])
A[0,0].set_ylabel('Energy (arb. units)'); A[1,0].set_ylabel('$u$ (eV)'); A[1,0].text(.0,.27,'limit',fontsize=7)
A[0,0].legend(loc='upper left',fontsize=7,handlelength=1.6); A[0,1].legend(loc='upper left',fontsize=7,handlelength=1.6); save(f,'S_rollback')
