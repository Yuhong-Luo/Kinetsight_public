"""Projected landscapes of Figure 2c: 579 DFT structures of reaction I, their MACE + GP energies and force residuals."""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from ase.io import read; from ase.geometry import find_mic; from pathlib import Path
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from sklearn.gaussian_process.kernels import RBF,WhiteKernel as W,ConstantKernel as Ck
plt.rcParams.update({'font.family':'Times New Roman','mathtext.fontset':'stix','font.size':9})
H=Path(__file__).resolve().parent
D=H.parents[1]/'data/ts_search/I'
a=read(D/'uniform/initial.traj');z=read(D/'uniform/final.traj');fr=np.arange(40,87);E0=a.get_potential_energy()

TH=27.  # display rotation in degrees
MP=np.genfromtxt(H/'surface/model_predictions.csv',delimiter=',',skip_header=1)
V=lambda b:find_mic(b.positions-a.positions,a.cell,a.pbc)[0][fr].ravel()
pool=read(H/'surface/structures.traj',':');e=np.array([b.get_potential_energy() for b in pool])-E0;src=np.array([b.info['src'] for b in pool])
ci=read(D/'direct/final_band.traj',':');ks=read(D/'uniform/ML-NEB.traj',':')
en=lambda L:np.array([b.get_potential_energy() for b in L])-E0
eci,eks=en(ci),en(ks)
# plane through IS, FS and the KinetSight TS; orthogonal, signed projection; then a rigid rotation for display
w=V(z);L=np.linalg.norm(w);u1=w/L;t=V(ks[int(eks.argmax())]);t=t-(t@u1)*u1;u2=t/np.linalg.norm(t)
th=np.radians(TH);c_,s_=np.cos(th),np.sin(th)
def pr(l):
    q=np.array([V(b) for b in l]);p,r=q@u1,q@u2;return np.c_[p*c_-r*s_,-p*s_-r*c_]
U=pr(pool);full=np.array([np.linalg.norm(V(b)) for b in pool]);oop=np.sqrt(np.clip(full**2-(U**2).sum(1),0,None))
assert len(MP)==len(pool) and (MP[:,0]==np.arange(len(pool))).all();res=MP[:,5]
pm=MP;ep=pm[:,1]
Uc,Uk=pr(ci),pr(ks);# lower envelope: drop a structure if another one nearby is lower by more than SL eV/A x distance
SL=4.
dd=np.linalg.norm(U[:,None]-U[None],axis=2);low=~((e[:,None]-e[None])>SL*dd+.02).any(1);print('lower envelope keeps',low.sum())
keep={}
for i in np.where(low)[0]:
    k=tuple(np.floor(U[i]/.04).astype(int))
    if k not in keep or e[i]<e[keep[k]]: keep[k]=i
for u,v in zip(Uc,eci):
    i=int(np.argmin(np.hypot(*(U-u).T)+abs(e-v)));assert abs(e[i]-v)<1e-4;keep[('m',i)]=i
for i in np.where(src=='KS_uniform')[0]: keep[('m',i)]=i
k=np.array(sorted(set(keep.values())));must=np.array([i in {v for q,v in keep.items() if q[0]=='m'} for i in k]);print('used',len(k),'of',len(U),'median out-of-plane distance %.2f A'%np.median(oop))
LE=0.25  # 0 = free choice; 0.3 fits equally well but overshoots into a false basin outside the data
def fit(v,sc,name):
    b=None;m=v[k].mean()
    for l in ((LE,) if name=='energy' and LE else (.15,.2,.25,.3,.35)):
        q=GPR(Ck(sc,(1e-3,10))*RBF(l,'fixed')+W(1e-2*sc,(1e-5,3e-2)),alpha=1e-6,n_restarts_optimizer=2,random_state=0).fit(U[k],v[k]-m)
        Ki=np.linalg.inv(q.kernel_(U[k]));lo=(Ki@(v[k]-m))/np.diag(Ki);r=np.sqrt((lo**2).mean())
        if b is None or r<b[0]: b=(r,abs(lo).mean(),l,q,m)
    print(name,'LOO MAE %.3f RMSE %.3f l %.2f'%(b[1],b[0],b[2]),b[3].kernel_);return b[3],b[4]
gE,mE=fit(e,.3,'energy');gP,mP=fit(ep,.3,'energy');gF,mF=fit(res,.05,'residual')
A=np.vstack([U,Uc,Uk]);pad=.09;x0,y0=A.min(0)-pad;x1,y1=A.max(0)+pad
gx,gy=np.linspace(x0,x1,320),np.linspace(y0,y1,320);xx,yy=np.meshgrid(gx,gy);Q=np.c_[xx.ravel(),yy.ravel()]
mu,sd=gE.predict(Q,return_std=True);mu=(mu+mE).reshape(xx.shape);sd=np.sqrt(np.clip(sd**2-gE.kernel_.k2.noise_level,0,None)).reshape(xx.shape)
mu2=(gP.predict(Q)+mP).reshape(xx.shape);gU,mU=fit(np.log(pm[:,2]),.3,'log 2sigma');un=np.exp(gU.predict(Q)+mU).reshape(xx.shape);UT=.05
rf=(gF.predict(Q)+mF).reshape(xx.shape);ext=(sd>.15).astype(float);ins=sd<=.15;df=(mu2-mu)[ins];tr=src=='KS_uniform';de=ep-e
print('MAP model-DFT inside: mean %.3f MAE %.3f max|.| %.3f p95 %.3f'%(df.mean(),abs(df).mean(),abs(df).max(),np.percentile(abs(df),95)))
j=np.unravel_index(np.argmax(np.where(ins,abs(mu2-mu),-1)),mu.shape);print('largest at',xx[j].round(2),yy[j].round(2),'DFT',mu[j].round(2),'model',mu2[j].round(2))
for nm,q in (('all non-training',~tr),('used in map, non-training',np.isin(np.arange(len(e)),k)&~tr),('training',tr),('CINEB',src=='CINEB')): print('STRUCT %s n=%d MAE %.3f max %.3f median 2s %.3f'%(nm,q.sum(),abs(de[q]).mean(),abs(de[q]).max(),np.median(pm[q,2])))
hi=e>1.0;print('E>1: MAE %.3f n=%d ; E<=1: MAE %.3f'%(abs(de[hi&~tr]).mean(),(hi&~tr).sum(),abs(de[~hi&~tr]).mean()))
it=int(eci.argmax());ii=int(np.argmin(np.hypot(*(U-Uc[it]).T)+abs(e-eci[it])));print('CI-NEB TS structure DFT %.3f model %.3f'%(e[ii],ep[ii]),'| map at KS TS, CI TS: DFT',(gE.predict(np.array([Uk[4],Uc[it]]))+mE).round(3),'model',(gP.predict(np.array([Uk[4],Uc[it]]))+mP).round(3))
ext2=((ext>0)|(un>UT)).astype(float);print('frame kept: DFT %.3f, model %.3f; 2s>%.2f covers %.3f of DFT-supported area'%(1-ext.mean(),1-ext2.mean(),UT,(un>UT)[ext==0].mean()));out=(gU.predict(U)+mU>np.log(UT))|(np.sqrt(np.clip(gE.predict(U,return_std=True)[1]**2-gE.kernel_.k2.noise_level,0,None))>.15);print('KinetSight training points outside',(out&tr).sum(),'| error in/out: %.3f / %.3f n=%d'%(abs(de[~out&~tr]).mean(),abs(de[out&~tr]).mean() if (out&~tr).any() else 0,(out&~tr).sum()))
si=np.sqrt(np.clip(gE.predict(U,return_std=True)[1]**2-gE.kernel_.k2.noise_level,0,None));print('DFT points outside boundary: CINEB %d, KinetSight %d, all %d'%((si[src=='CINEB']>.15).sum(),(si[src=='KS_uniform']>.15).sum(),(si>.15).sum()));print('supported fraction %.2f'%(1-ext.mean()),'frame',round(x1-x0,2),round(y1-y0,2))
o=ext>0;print('extrapolated energy range %.2f to %.2f, inside %.2f to %.2f'%(mu[o].min(),mu[o].max(),mu[~o].min(),mu[~o].max()));print('fit at IS TS FS',(gE.predict(Uk[[0,4,8]])+mE).round(2),'DFT',eks[[0,4,8]].round(2),eci[[0,int(eci.argmax()),8]].round(2),'path y',Uk[:,1].round(2),'path x',Uk[:,0].round(2),'res range',res.min().round(2),res.max().round(2))
em=LinearSegmentedColormap.from_list('s',["#76a9d6","#99cfc9","#c9dfb2","#f5efbd","#f8d6a0","#eba978","#d47766","#b84a5d"]);fm=LinearSegmentedColormap.from_list('f',["#f7fbff","#d7ecf2","#b7d9c4","#f5efbd","#f5c979","#de785f","#a5284c"])
lv=np.linspace(-.9,1.5,25);fl=np.linspace(.8,1.7,19)
