"""MACE + 17-point GP energies and DFT - MACE force residuals for structures.traj. Needs MACE_MODEL_PATH.
Usage: predict.py [output.csv] [stride]"""
from model import *
H=Path(__file__).resolve().parent
out=sys.argv[1] if len(sys.argv)>1 else H/'model_predictions.csv'; step=int(sys.argv[2]) if len(sys.argv)>2 else 1
gp,calc=make(); o=[]
for i,a in list(enumerate(read(H/'structures.traj',':')))[::step]:
    b=a.copy(); b.set_constraint(); b.calc=calc; e=b.get_potential_energy(); u,m=calc.results['uncertainty'],calc.results['mlp_energy']
    d=np.linalg.norm(a.get_forces(apply_constraint=False)-mace_ef(a)[1],axis=1); o.append((i,e+489.69962151,u,m,d[40:].max(),d.max()))
np.savetxt(out,o,delimiter=',',comments='',fmt=['%d']+['%.10g']*5,header='structure,mace_gp_relative_eV,mace_gp_2sigma_eV,mace_energy_eV,max_force_residual_free_atoms_eV_A,max_force_residual_all_atoms_eV_A')
