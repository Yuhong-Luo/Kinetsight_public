#!/usr/bin/env python3
from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

import numpy as np
from ase.calculators.vasp import Vasp
from ase.io import read
from catlearn.optimize.mlneb2 import MLNEB2

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

VASP = os.environ["ASE_VASP_COMMAND"]


def constraint_signature(atoms):
    return tuple(sorted(repr(c) for c in atoms.constraints))


def endpoint_preflight():
    for name in ("initial.traj", "final.traj"):
        if not Path(name).is_file():
            raise SystemExit(f"Missing endpoint trajectory: {name}")
    ini = read("initial.traj", index=-1)
    fin = read("final.traj", index=-1)
    if len(ini) != len(fin):
        raise SystemExit("IS/FS atom-count mismatch")
    if ini.get_chemical_symbols() != fin.get_chemical_symbols():
        raise SystemExit("IS/FS atom-order mismatch")
    if not np.allclose(ini.cell.array, fin.cell.array, atol=1e-8):
        raise SystemExit("IS/FS cell mismatch")
    if constraint_signature(ini) != constraint_signature(fin):
        raise SystemExit("IS/FS constraint mismatch")
    for label, atoms in (("IS", ini), ("FS", fin)):
        energy = atoms.get_potential_energy()
        forces = atoms.get_forces(apply_constraint=False)
        if not np.isfinite(energy) or not np.isfinite(forces).all():
            raise SystemExit(f"{label} endpoint energy/forces are not finite")
    return ini


def main():
    ini = endpoint_preflight()
    if os.environ.get("MLNEB_PREFLIGHT_ONLY") == "1":
        print("MLNEB endpoint/script preflight passed")
        return

    mode = os.environ.get("MLNEB_MODE", "fresh").lower()
    if mode == "fresh":
        if Path("evaluated_structures.traj").exists():
            raise SystemExit("Fresh mode refused: evaluated_structures.traj already exists")
        interpolation = "idpp"
        restart = False
    elif mode == "restart":
        for name in ("evaluated_structures.traj", "last_predicted_path.traj"):
            if not Path(name).is_file():
                raise SystemExit(f"Restart mode missing: {name}")
        if len(read("last_predicted_path.traj", ":")) != 14:
            raise SystemExit("Restart path does not contain exactly 14 images")
        interpolation = "last_predicted_path.traj"
        restart = True
    else:
        raise SystemExit("MLNEB_MODE must be fresh or restart")

    magmoms = [1.0 if s == "Al" else 0.0 for s in ini.get_chemical_symbols()]
    calc = Vasp(
        command=VASP,
        nwrite=1, lwave=False, lcharg=False, lvtot=False,
        isym=0, gga="PE", ivdw=11, encut=400,
        algo="Normal", prec="Accurate", lreal="Auto",
        istart=0, icharg=2, nelm=300, nelmdl=-15, ediff=1e-6,
        ispin=2, magmom=magmoms, ismear=0, sigma=0.05,
        nsw=0, isif=2, ibrion=-1,
        kpts=(1, 1, 1), gamma=False, kpar=1, lplane=True,
    )
    neb = MLNEB2(
        start="initial.traj", end="final.traj",
        ase_calc=copy.deepcopy(calc), n_images=14,
        interpolation=interpolation, mic=True, restart=restart,
        # Deliberately match the validated benchmark:
        # wf_threshold omitted -> customized MLNEB2 default 0.8 A.
        # force_consistent omitted -> MLNEB2 default None.
    )
    neb.run(
        fmax=0.05, unc_convergence=0.05, steps=500,
        trajectory="ML-NEB.traj", acquisition="acq_5",
        dt=0.025, ml_steps=750, max_step=0.25,
        sequential=False, full_output=True,
    )


if __name__ == "__main__":
    main()
