"""Collect existing DFT points of reaction I (Gamma-only settings), dedupe, project on (d, y)."""
from ase.io import read,write
from ase.geometry import find_mic
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent; D=H.parents[2]/'data/ts_search/I'
ini=read(D/'uniform/initial.traj'); out=[];seen=[]
src=[('KS_uniform',D/'uniform/training_set.traj'),('KS_EW10',D/'EW10/training_set.traj'),('KS_EWY',D/'EW_Young/training_set.traj'),('CatLearn',D/'MLNEB/evaluated_structures.traj'),('CINEB',D/'direct/ase-cineb.traj')]
src+=[('KS_'+p.parent.name,p) for p in sorted(D.glob('sweeps/EW10/111_n*/training_set.traj'))]
src+=[('KSn'+p.parent.name,p) for p in sorted(D.glob('sweeps/KinetSight_MLNEB_nimages/*/training_set.traj'))]
for n,p in src:
    k=t=0
    for i,a in enumerate(read(p,':')):
        t+=1
        try:e=a.get_potential_energy();f=a.get_forces(apply_constraint=False)
        except Exception: continue
        if len(a)!=87: continue
        dx=find_mic(a.positions-ini.positions,ini.cell,ini.pbc)[0]
        if any(abs(e-e2)<1e-5 and np.abs(dx-d2).max()<1e-3 for e2,d2 in seen): continue
        seen.append((e,dx)); P=ini.positions+dx
        from ase.calculators.singlepoint import SinglePointCalculator as S
        b=ini.copy(); b.positions=P; b.calc=S(b,energy=e,forces=f); b.info.update(src=n,frame=i,d=float(np.linalg.norm(P[82]-P[81])),y=float(P[82,1])); out.append(b);k+=1
    print(n,'frames',t,'new',k)
write(H/'structures.traj',out)
d=np.array([b.info['d'] for b in out]);y=np.array([b.info['y'] for b in out]);e=np.array([b.get_potential_energy() for b in out])+489.69962
print(len(out),'d',d.min(),d.max(),'y',y.min(),y.max(),'E',e.min(),e.max(), 'fixed-atom drift',max(np.abs((b.positions-ini.positions)[:40]).max() for b in out))
H=np.histogram2d(d,y,bins=[np.arange(1.0,4.01,.25),np.arange(.8,2.81,.2)]); print(H[0].astype(int)); print(H[1],H[2])
