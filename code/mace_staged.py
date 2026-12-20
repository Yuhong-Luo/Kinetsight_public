import sys,copy,csv
from pathlib import Path
import torch,numpy as np
from ase.io import read,write
from ase.geometry import find_mic
from ase.mep import NEB
from ase.optimize import FIRE
from mace.calculators import MACECalculator
torch.set_num_threads(1)
import os
model=Path(os.environ['MACE_MODEL_PATH'])
case=sys.argv[1]
out=Path.cwd()/case
out.mkdir(exist_ok=False)
src=Path(__file__).resolve().parents[1]/'data/ts_search'/case/'uniform'
a,b=[read(src/(s+'.traj')) for s in ('initial','final')]
d=find_mic(b.positions-a.positions,a.cell,a.pbc)[0]
k=np.sqrt(8/np.linalg.norm(d))
print(src,k,model)
images=[a]+[a.copy() for _ in range(7)]+[b]
neb=NEB(images,k=k,climb=True,method='improvedtangent')
neb.interpolate(method='idpp',mic=True,apply_constraint=True)
calc=MACECalculator(model_paths=str(model),device='cpu',default_dtype='float32')
for x in images:
 x.calc=copy.copy(calc)
 x.calc.reset()
neb.climb=False
FIRE(neb,trajectory=str(out/"warmup.traj")).run(fmax=.15,steps=90)
neb.climb=True
opt=FIRE(neb,trajectory=str(out/'history.traj'))
assert opt.run(fmax=.05,steps=600)
e=np.array([x.get_potential_energy() for x in images])
s=np.cumsum([0]+[np.linalg.norm(find_mic(y.positions-x.positions,a.cell,a.pbc)[0]) for x,y in zip(images,images[1:])])
write(out/'final.traj',images)
with (out/'profile.csv').open('w') as f:
 w=csv.writer(f)
 w.writerow(['image','arc_length_A','reaction_coordinate','MACE_relative_eV'])
 w.writerows(zip(range(9),s,s/s[-1],e-e[0]))
print(e-e[0],s/s[-1])
