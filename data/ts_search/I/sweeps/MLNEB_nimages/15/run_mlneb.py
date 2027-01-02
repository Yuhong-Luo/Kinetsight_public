#!/usr/bin/env python3
"""Original CatLearn MLNEB run for CH diffusion, KPOINT=111, n_images=15, EDIFF=1e-7."""

from __future__ import annotations

import copy
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")

from ase.calculators.vasp import Vasp
from catlearn.optimize.mlneb import MLNEB
from catlearn.optimize.tools import plotneb


sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

for stale in (
    "evaluated_structures.traj",
    "results_neb.csv",
    "results_neb_interpolation.csv",
    "last_predicted_path.traj",
    "all_predicted_paths.traj",
    "ML-NEB.traj",
    "MLNEB.pdf",
):
    Path(stale).unlink(missing_ok=True)

ase_calculator = Vasp(
    command=None,
    encut=400,
    xc="pbe",
    gga="PE",
    ivdw=11,
    lwave=False,
    lcharg=False,
    ismear=1,
    sigma=0.1,
    algo="Fast",
    ediffg=-0.02,
    ediff=1e-7,
    isif=2,
    istart=0,
    isym=0,
    nelm=400,
    nelmdl=-15,
    lplane=True,
    lreal="Auto",
    lvtot=False,
    prec="Accurate",
    ispin=2,
    npar=8,

    kpts=(1, 1, 1),
    nsw=0,
    ibrion=-1,
)

neb_catlearn = MLNEB(
    start="initial.traj",
    end="final.traj",
    ase_calc=copy.deepcopy(ase_calculator),
    n_images=15,
    interpolation="idpp",
    mic=True,
)

neb_catlearn.run(fmax=0.05, trajectory="ML-NEB.traj")
plotneb(trajectory="ML-NEB.traj", view_path=False)
