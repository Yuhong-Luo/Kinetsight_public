#!/usr/bin/env python3
"""Plain ASE CI-NEB baseline for CH diffusion, KPOINT=111, n_images=15."""

from __future__ import annotations

import shutil
from pathlib import Path

from ase.calculators.vasp import Vasp
from ase.io import read
try:
    from ase.mep import NEB, idpp_interpolate
except ImportError:
    from ase.neb import NEB, idpp_interpolate
from ase.optimize import BFGS


ROOT = Path(__file__).resolve().parent
N_INTERMEDIATE_IMAGES = 13
N_TOTAL_IMAGES = N_INTERMEDIATE_IMAGES + 2

restart_traj = ROOT / "ase-cineb.traj"
if restart_traj.exists():
    previous = read(restart_traj, ":")
    if len(previous) < N_TOTAL_IMAGES:
        raise RuntimeError(f"Cannot restart from {restart_traj}: only {len(previous)} frames")
    images = [atoms.copy() for atoms in previous[-N_TOTAL_IMAGES:]]
    print(f"Restarting CI-NEB from last {N_TOTAL_IMAGES} images in {restart_traj}", flush=True)
else:
    for index in range(1, N_INTERMEDIATE_IMAGES + 1):
        shutil.rmtree(ROOT / f"image_{index:02d}", ignore_errors=True)

    initial = read(ROOT / "initial.traj", "-1")
    final = read(ROOT / "final.traj", "-1")

    images = [initial]
    for _ in range(N_INTERMEDIATE_IMAGES):
        images.append(initial.copy())
    images.append(final)

neb = NEB(images, climb=True, parallel=False)
if not restart_traj.exists():
    neb.interpolate(method="idpp", mic=True)
    try:
        idpp_interpolate(neb, fmax=0.05, steps=100, mic=True)
    except TypeError:
        idpp_interpolate(neb, fmax=0.05, steps=100)

for index, image in enumerate(images[1:-1], start=1):
    image.calc = Vasp(
        directory=str(ROOT / f"image_{index:02d}"),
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
        nsw=0,
            prec='Accurate',
        sigma=0.1,
    )

opt = BFGS(
    neb,
    trajectory="ase-cineb.traj",
    logfile="ase-cineb.log",
    maxstep=0.04,
    append_trajectory=True,
)
opt.run(fmax=0.05)
