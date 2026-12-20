#!/usr/bin/env python3
"""KinetSight MACE-delta EW-CI-NEB for a Zeolite endpoint pair."""

import os
from pathlib import Path
import os

from ase.calculators.vasp import Vasp
from ase.io import read

from KinetSight.optimize import MACEBaselineCalculator, MLNEB


root = Path(__file__).resolve().parent
restart = os.environ.get("MLNEB_RESTART", "false").lower() == "true"
vasp = Vasp(
    algo="Normal", ediff=1e-6, ediffg=-0.02, encut=400,
    gga="PE", ivdw=11, ibrion=-1, icharg=1, isif=2, isym=0,
    ismear=0, ispin=2, kpts=(1, 1, 1), lcharg=False,
    lreal="Auto", lwave=False, magmom=[1.0] * 4 + [0.0] * 306,
    nelm=300, npar=1, nsw=0, prec="Accurate", sigma=0.05,
)
mace = MACEBaselineCalculator(
    model_path=os.environ["MACE_MODEL_PATH"],
    device="cuda",
    default_dtype="float32",
)

neb = MLNEB(
    start=read(root / "initial.traj", -1),
    end=read(root / "final.traj", -1),
    ase_calc=vasp,
    n_images=9,
    interpolation="idpp",
    mic=True,
    use_chgcar=True,
    wf_dir="saved_wavefunctions",
    wf_threshold=0.80,
    mlp_calculator=mace,
    delta=True,
    gp_mode="kinetsight",
    gp_force_mode="analytic",
    gp_optimizer="scipy_lbfgsb",
    gp_optimizer_max_iter=None,
    gp_max_cg_iterations=None,
    restart=restart,
    spring_mode="energy_weighted",
)
neb.run(
    fmax=0.05,
    trajectory="ML-NEB.traj",
    acquisition="uncertainty_then_ucb",
    diagnostics=True,
    ml_steps=750,
    uncertainty_gated_ml_steps=True,
    full_ml_uncertainty=0.05,
    mid_ml_uncertainty=0.20,
    mid_uncertainty_ml_steps=400,
    high_uncertainty_ml_steps=400,
)
