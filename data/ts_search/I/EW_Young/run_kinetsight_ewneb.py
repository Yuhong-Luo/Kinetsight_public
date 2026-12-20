#!/usr/bin/env python3
"""Fresh 1x1x1, 9-image DFT-backed KinetSight EW-NEB benchmark.

The electronic-structure and MLNEB settings intentionally match the four
uniform-spring cases.  The controlled change is the spring
distribution: ``energy_weighted`` instead of ``uniform``.  If SPRING_K is
unset, KinetSight uses the same system-dependent automatic lower spring as the
historical run.  The benchmark submission caps the upper spring at the
MACE-tested value of 10 eV/A^2.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
from typing import Optional

import numpy as np
from ase.calculators.vasp import Vasp
from ase.io import read, write

from KinetSight.optimize import MACEBaselineCalculator, MLNEB


ROOT = Path(__file__).resolve().parent


def optional_float(name: str) -> Optional[float]:
    value = os.environ.get(name, "").strip()
    if not value or value.lower() in {"none", "null", "auto"}:
        return None
    return float(value)


def optional_int(name: str) -> Optional[int]:
    value = os.environ.get(name, "").strip()
    if not value or value.lower() in {"none", "null", "auto"}:
        return None
    return int(value)


def bool_env(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def clean_fresh_outputs() -> None:
    for name in (
        "training_set.traj",
        "predict_neb_path.traj",
        "path_history.traj",
        "path_history.csv",
        "ML-NEB.traj",
        "ewneb_result.json",
    ):
        (ROOT / name).unlink(missing_ok=True)


def same_geometry(left, right, atol: float = 1e-7) -> bool:
    return (
        len(left) == len(right)
        and np.allclose(left.cell.array, right.cell.array, atol=atol, rtol=0.0)
        and np.allclose(left.positions, right.positions, atol=atol, rtol=0.0)
    )


def reorder_restart_training_set(initial, final) -> None:
    """Keep true endpoints first/last for MLNEB's restart convention."""
    path = ROOT / "training_set.traj"
    if not path.exists():
        raise FileNotFoundError("MLNEB_RESTART requested without training_set.traj")
    previous = read(path, index=":")
    interior = [
        image for image in previous
        if not same_geometry(image, initial) and not same_geometry(image, final)
    ]
    write(path, [initial] + interior + [final])
    print(
        f"EWNEB_RESTART_REORDERED={len(previous)}->{len(interior) + 2}",
        flush=True,
    )


def main() -> None:
    os.chdir(ROOT)
    restart = bool_env("MLNEB_RESTART", False)
    initial = read(ROOT / "initial.traj", "-1")
    final = read(ROOT / "final.traj", "-1")
    if restart:
        reorder_restart_training_set(initial, final)
        (ROOT / "ewneb_result.json").unlink(missing_ok=True)
    else:
        clean_fresh_outputs()

    spring_mode = os.environ.get("SPRING_MODE", "energy_weighted")
    spring_k = optional_float("SPRING_K")
    spring_k_max = optional_float("SPRING_K_MAX")
    spring_kwargs = {"spring_mode": spring_mode}
    if spring_k is not None:
        spring_kwargs["k"] = spring_k
    if spring_k_max is not None:
        spring_kwargs["k_max"] = spring_k_max

    ase_calculator = Vasp(
        algo="Fast",
        ediff=1e-7,
        ediffg=-0.02,
        encut=400.0,
        gga="PE",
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
        lreal="Auto",
        lvtot=False,
        lwave=False,
        nelm=400,
        nelmdl=-15,
        npar=8,
        nsw=0,
        prec="Accurate",
        sigma=0.1,
    )

    mace_calc = MACEBaselineCalculator(
        model_path=os.environ.get(
            "MACE_MODEL_PATH",
            "mace-mpa-0-medium.model",
        ),
        device=os.environ.get("MACE_DEVICE", "cpu"),
        default_dtype=os.environ.get("MACE_DTYPE", "float32"),
    )

    neb = MLNEB(
        start=initial,
        end=final,
        ase_calc=ase_calculator,
        n_images=9,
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
        restart=restart,
        **spring_kwargs,
    )

    manifest = {
        "case": os.environ.get("BENCHMARK_CASE", ROOT.parents[1].name),
        "python": platform.python_version(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "kpoints": [1, 1, 1],
        "n_images": 9,
        "spring_mode": neb.spring_mode,
        "spring_k_min_ev_a2": float(neb.spring),
        "spring_k_max_ev_a2": float(neb.spring_max),
        "fmax_eva": 0.05,
        "acquisition": "uncertainty_then_ucb",
        "restart": restart,
        "historical_control": str(
            ROOT.parent / "uniform"
        ),
    }
    (ROOT / "ewneb_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print("EWNEB_BENCHMARK_CONFIG=" + json.dumps(manifest, sort_keys=True), flush=True)

    neb.run(
        fmax=0.05,
        trajectory="ML-NEB.traj",
        acquisition="uncertainty_then_ucb",
        steps=optional_int("MAX_DFT_STEPS"),
        diagnostics=True,
    )

    training = read(ROOT / "training_set.traj", index=":")
    path = read(ROOT / "ML-NEB.traj", index=":")[-9:]
    energies = np.asarray(
        [image.get_potential_energy() for image in path], dtype=float
    )
    result = {
        **manifest,
        "run_returned": True,
        "mace_model_evaluations": int(mace_calc.model_evaluations),
        "dft_calls_including_endpoints": len(training),
        "bo_iterations": int(neb.iter),
        "reported_max_force_eva": float(neb.max_abs_forces),
        "forward_barrier_ev": float(np.max(energies) - energies[0]),
        "reaction_energy_ev": float(energies[-1] - energies[0]),
        "path_relative_energies_ev": (energies - energies[0]).tolist(),
    }
    (ROOT / "ewneb_result.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print("EWNEB_BENCHMARK_RESULT=" + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
