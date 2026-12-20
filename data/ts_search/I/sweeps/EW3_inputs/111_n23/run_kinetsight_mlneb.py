#!/usr/bin/env python3
"""KinetSight MACE-delta MLNEB for CH diffusion, KPOINT=111, n_images=23."""

from __future__ import annotations

from pathlib import Path
import os

from ase.calculators.vasp import Vasp
from ase.io import read

from KinetSight.optimize import MACEBaselineCalculator, MLNEB


ROOT = Path(__file__).resolve().parent

for stale in (
    "training_set.traj",
    "predict_neb_path.traj",
    "path_history.traj",
    "path_history.csv",
    "ML-NEB.traj",
):
    (ROOT / stale).unlink(missing_ok=True)

ase_calculator = Vasp(
    algo='Fast',
    ediff=1e-07,
    ediffg=-0.02,
    encut=400.0,
    gga='PE',
    ibrion=-1,
    icharg=1,
    isif=2,
    ismear=1,
    ispin=2,
    istart=0,
    isym=0,
    ivdw=11,
    kpts=(1, 1, 1),
    lcharg=False,
    lplane=True,
    lreal='Auto',
    lvtot=False,
    lwave=False,
    nelm=400,
    nelmdl=-15,
    npar=8,
    nsw=0,
    prec='Accurate',
    sigma=0.1,
)

mace_calc = MACEBaselineCalculator(
    model_path=os.environ["MACE_MODEL_PATH"],
    device="cpu",
    default_dtype="float32",
)

neb = MLNEB(
    start=read(ROOT / "initial.traj", "-1"),
    end=read(ROOT / "final.traj", "-1"),
    ase_calc=ase_calculator,
    n_images=23,
    k=3.167377355968501,
    spring_mode="energy_weighted",
    k_max=9.502132067905505,
    interpolation="idpp",
    mic=True,
    use_chgcar=True,
    wf_dir="saved_wavefunctions",
    wf_threshold=0.80,
    mlp_calculator=mace_calc,
    delta=True,
    gp_mode="kinetsight",
    gp_force_mode="analytic",
    gp_optimizer="scipy_lbfgsb",
    gp_optimizer_max_iter=None,
    gp_max_cg_iterations=None,
)
neb.run(
    fmax=0.05,
    trajectory="ML-NEB.traj",
    acquisition="uncertainty_then_ucb",
    diagnostics=True,
    acquisition_repeat_guard=True,
    acquisition_repeat_limit=2,
    acquisition_repeat_rms_threshold=0.03,
)
