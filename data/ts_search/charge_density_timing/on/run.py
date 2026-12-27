#!/bin/env python3
from ase.io import read
from ase.optimize import BFGS
from ase.calculators.vasp import Vasp
import shutil
import copy
from catlearn.optimize.mlneb2 import MLNEB2
import sys
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
 
""" Example to run ML-NEB using the VASP calculator.
    Make sure you have set a single-point calculation (for VASP nsw=0).
    The trajectory files for the initial and final end-points are located
    in the 'optimized_structures' directory.
 
"""
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

 

ase_calculator = Vasp(setups={'base': 'recommended'},
	xc='pbe',  #####setting the xc correlation functional ####over defining######
	gga='PE',  #####Is this for the pseudopotential######String Tag###over defining######
    ivdw=11,   #####Not present in ASE documentation
    nwrite=1,   #####int Tag
    encut=400.00,  #####Float Tag
    algo='Fast',     ###String Tag
    prec='Accurate', ###String Tag
    lreal='A', ####special TAG (as per ASE documentation)
    istart=0,  ####int Tag
    nelm=300,  #####int Tag
    ediff=1e-05, ####exp keys
    nelmdl=-10, #####int Tag
    isym=2,  ####int Tag
    ispin=2, ####int Tag
    ismear=1,    ####int Tag
       sigma=0.1,  ####Float Tag
    npar=8,      ####int Tag
    lplane=True, ####Boolean Tag
	lwave=False,  ####Boolean Tag
	lcharg=False, ####Boolean Tag
    lvtot=False, ####Boolean Tag
	kpts=(4, 5, 1),
        nsw=0, 
    )
 
 
####### CatLearn NEB:
####### CatLearn NEB:
# Optimize initial state:
slab = read('./initial.traj')
slab.set_calculator(copy.deepcopy(ase_calculator))
qn = BFGS(slab, trajectory='initial.traj')
qn.run(fmax=0.01)   

# Optimize final state:
slab = read('./final.traj')
slab.set_calculator(copy.deepcopy(ase_calculator))
qn = BFGS(slab, trajectory='final.traj')
qn.run(fmax=0.01)

neb_catlearn = MLNEB2(start='initial.traj', end='final.traj',
                     ase_calc=copy.deepcopy(ase_calculator),
                     n_images=10,
                     interpolation='idpp',mic=True,
                     #restart=True,
                     )
 
neb_catlearn.run(fmax=0.05, trajectory='ML-NEB.traj')
 
from catlearn.optimize.tools import plotneb
plotneb(trajectory='ML-NEB.traj', view_path=True)