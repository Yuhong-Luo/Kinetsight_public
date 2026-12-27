"""MACE-MPA-0 + GP residual model of the reaction I KinetSight run (17 DFT points)."""
import sys,os
from pathlib import Path
import numpy as np, torch
R=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(R/'code'))
from ase.io import read
from ase.geometry import find_mic
from mace.calculators import MACECalculator
from KinetSight.regression.gaussian_process import GaussianProcess
from KinetSight.optimize.mlneb import ASECalc,_DeltaASECalc
D=R/'data/ts_search/I'
MODEL=os.environ['MACE_MODEL_PATH']  # mace-mpa-0-medium.model
torch.set_num_threads(int(os.environ.get('NT','2')))
ini=read(D/'uniform/initial.traj'); fin=read(D/'uniform/final.traj')
mace=MACECalculator(model_paths=str(MODEL),device='cpu',default_dtype='float32')
fixed=np.unique(np.concatenate([c.index for c in ini.constraints]))
free=np.setdiff1d(np.arange(len(ini)),fixed); mask=np.sort(np.concatenate([3*free,3*free+1,3*free+2]))
def flat(a): return (ini.positions+find_mic(a.positions-ini.positions,ini.cell,ini.pbc)[0]).ravel()
def mace_ef(a):
    b=a.copy(); b.calc=mace; return b.get_potential_energy(),b.get_forces(apply_constraint=False)
def make(train=None):
    train=train or read(D/'uniform/training_set.traj',':')
    X,y,g=[],[],[]
    for a in train:
        e,f=mace_ef(a); X.append(flat(a)[mask]); y.append(a.get_potential_energy()-e)
        g.append(-(a.get_forces(apply_constraint=False)-f).ravel()[mask])
    X,y,g=map(np.array,(X,y,g)); m=y.max(); t=y-m; s=1e-3+np.std(t)**2
    d=np.linalg.norm(find_mic(fin.positions-ini.positions,ini.cell,ini.pbc)[0])
    k=[dict(type='gaussian',width=d/2,dimension='single',scaling=s,bounds=((.1,d),),scaling_bounds=((s,s),)),
       dict(type='noise_multi',hyperparameters=[.005,.0005],bounds=((.001,.005),(.0005,.002)))]
    gp=GaussianProcess(train_fp=X,train_target=t,gradients=g,eval_gradients=True,kernel_list=k,regularization=0.,
      regularization_bounds=(0.,0.),optimize_hyperparameters=False,scale_data=False,fix_width=False,single_width=True,
      lengthscale_bounds=(.1,d),max_cg_iterations=None,optimizer='scipy_lbfgsb',optimizer_max_iter=None)
    gp.optimize_hyperparameters(global_opt=False)
    c=ASECalc(gp=gp,index_constraints=mask,scaling_targets=m,force_mode='analytic',mic_reference_positions=ini.positions,mic_cell=np.array(ini.cell),mic_pbc=ini.pbc)
    return gp,_DeltaASECalc(c,mace)
