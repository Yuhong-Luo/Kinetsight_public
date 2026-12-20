#!/usr/bin/env python3
"""Pure ASE-FIRE geometry optimization with VASP force evaluations."""

from __future__ import annotations

import json
import os
from pathlib import Path

from ase.io import read, write
from ase.optimize import FIRE

from gp_delta_active_utils import free_fmax
from run_gp_delta_relax_vasp_inputs import VaspInputSinglePointCalculator


ROOT = Path.cwd()


def main() -> None:
    target = float(os.environ.get("TRUE_FMAX", "0.03"))
    max_steps = int(os.environ.get("ASE_FIRE_STEPS", "200"))
    maxstep = float(os.environ.get("ASE_FIRE_MAXSTEP", "0.04"))

    atoms = read(os.environ.get("INITIAL_POSCAR", "POSCAR"))
    calculator = VaspInputSinglePointCalculator(ROOT / "ase_fire_dft_steps")
    atoms.calc = calculator
    history: list[dict] = []

    def monitor() -> None:
        record = {
            "ase_step": len(history),
            "dft_calls": calculator.counter,
            "energy": float(atoms.get_potential_energy()),
            "true_fmax": float(free_fmax(atoms)),
        }
        history.append(record)
        (ROOT / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        print(
            f"ASE FIRE {record['ase_step']}: calls={record['dft_calls']} "
            f"E={record['energy']:.8f} fmax={record['true_fmax']:.5f}",
            flush=True,
        )

    optimizer = FIRE(
        atoms,
        trajectory=str(ROOT / "ase_fire.traj"),
        logfile=str(ROOT / "ase_fire.log"),
        maxstep=maxstep,
    )
    optimizer.attach(monitor, interval=1)
    converged = bool(optimizer.run(fmax=target, steps=max_steps))
    final = atoms.copy()
    final.calc = None
    write(ROOT / "final.traj", final)
    summary = {
        "optimizer": "ASE_FIRE",
        "converged": converged,
        "target_fmax_ev_a": target,
        "dft_calls": calculator.counter,
        "final_true_fmax_ev_a": history[-1]["true_fmax"] if history else None,
    }
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
