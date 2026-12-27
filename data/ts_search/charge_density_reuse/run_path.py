"""Run one fresh, nine-image, uniform-spring KinetSight CI-NEB path on ARC."""

import argparse
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
from ase.calculators.vasp import Vasp
from ase.io import read


SYSTEMS = ("CH_diffusion", "Cu_migration", "Ni_coupling", "RhCu-CH+CH-C2H2")
N_IMAGES = 9
FMAX = 0.05
UNC = 0.05


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def electronic_record(directory):
    """Use VASP's own messages to distinguish a cache hit from atomic densities."""
    out = (directory / "OUTCAR").read_text(errors="replace")
    log = (directory / "vasp.out").read_text(errors="replace")
    scf = (directory / "OSZICAR").read_text(errors="replace")
    icharg = re.search(r"ICHARG\s*=\s*(\d+)\s+charge:", out)
    istart = re.search(r"ISTART\s*=\s*(\d+)\s+job", out)
    hit = re.search(r"charge[- ]density read from file[^\n]*", log, re.I)
    atomic = re.search(r"charge density of overlapping atoms calculated", out, re.I)
    gpu = re.search(r"Offloading initialized[^\n]*?\b(\d+) GPUs? detected", out, re.I)
    elapsed = re.search(r"Elapsed time \(sec\):\s*([\d.]+)", out)
    wave = re.search(r"WAVECAR not read", log, re.I)
    return {
        "icharg": int(icharg[1]) if icharg else None,
        "istart": int(istart[1]) if istart else None,
        "density_message": hit[0].strip() if hit else atomic[0] if atomic else None,
        "density_source": "cached" if hit else "atomic" if atomic else "unknown",
        "wavecar_not_read": bool(wave),
        "gpu_count": int(gpu[1]) if gpu else None,
        "ediff_reached": "aborting loop because EDIFF is reached" in out,
        "scf_steps": len(re.findall(r"^\s*(?:DAV|RMM|CG|DMP):\s*\d+", scf, re.M)),
        "vasp_elapsed_s": float(elapsed[1]) if elapsed else None,
        "poscar_sha256": file_hash(directory / "POSCAR"),
    }


class AuditedVasp(Vasp):
    def __init__(self, reuse):
        super().__init__(directory=".", txt="vasp.out", pp="pbe")
        self.reuse = reuse
        self.calls = 0
        self.hits = 0
        self.atomic = 0
        self.scf_steps = 0
        self.vasp_elapsed = 0.0
        self.audit_notes = []

    def calculate(self, *args, **kwargs):
        self.calls += 1
        started = time.perf_counter()
        record = {"call": self.calls, "requested_icharg": self.int_params["icharg"]}
        try:
            super().calculate(*args, **kwargs)
            record.update(electronic_record(Path(self.directory)))
            expected = "cached" if record["requested_icharg"] == 1 else "atomic"
            source = record["density_source"]
            if record["icharg"] not in (None, record["requested_icharg"]) or source not in ("unknown", expected):
                raise RuntimeError("VASP charge initialization disagrees with the requested ICHARG")
            if expected == "cached" and (not self.reuse or self.calls == 1):
                raise RuntimeError("Unexpected CHGCAR reuse")
            if record["istart"] not in (None, 0) or record["gpu_count"] not in (None, 1):
                raise RuntimeError("VASP reports a different restart or GPU configuration")
            missing = [key for key in ("ediff_reached", "wavecar_not_read", "gpu_count", "scf_steps",
                                       "vasp_elapsed_s") if not record[key]]
            if source == "unknown":
                missing.append("density_source")
            if missing:
                self.audit_notes.append({"call": self.calls, "unverified": missing})
            self.hits += int(source == "cached")
            self.atomic += int(source == "atomic")
            self.scf_steps += record["scf_steps"]
            self.vasp_elapsed += record["vasp_elapsed_s"] or 0.0
        except Exception as exc:
            record["error"] = str(exc)
            raise
        finally:
            record["ase_wall_s"] = time.perf_counter() - started
            with Path("dft_calls.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=SYSTEMS, required=True)
    parser.add_argument("--reuse", choices=("on", "off"), required=True)
    parser.add_argument("--inputs", type=Path, help="Directory of the Young endpoint and VASP inputs")
    args = parser.parse_args()
    inputs = args.inputs or Path(__file__).resolve().parent / "images_inputs" / args.system
    inputs = inputs.resolve()
    reuse = args.reuse == "on"
    state = ("training_set.traj", "path_history.traj", "ML-NEB.traj", "active_path.traj",
             "dynamic_initial_guess.traj", "saved_wavefunctions", "CHGCAR", "WAVECAR",
             "dft_calls.jsonl", "run_config.json", "result.json")
    existing = [name for name in state if Path(name).exists()]
    if inputs == Path.cwd() or existing:
        raise RuntimeError(f"Use a fresh working directory separate from the inputs. Existing state: {existing}")

    import torch
    from KinetSight.optimize import MACEBaselineCalculator, MLNEB

    started = time.perf_counter()
    # The Young drivers specified no seed. Give both arms the same RNG state.
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    initial, final = [read(inputs / name, -1) for name in ("initial.traj", "final.traj")]
    calc = AuditedVasp(reuse)
    calc.read_incar(inputs / "INCAR")
    calc.read_kpoints(inputs / "KPOINTS")
    if tuple(calc.input_params["kpts"]) != (1, 1, 1):
        raise ValueError("This benchmark requires a 1 × 1 × 1 mesh")
    # One MPI rank on the GPU. All four Young inputs used CPU-specific NPAR.
    calc.set(npar=None, ncore=1, istart=0, icharg=2, lcharg=False, lwave=False)
    model = os.environ["MACE_MODEL_PATH"]
    device = os.environ.get("MACE_DEVICE", "cpu")
    config = {
        "system": args.system, "reuse": reuse, "seed": 0, "images": N_IMAGES,
        "spring": "uniform", "climb": True, "interpolation": "idpp", "restart": False,
        "kpoints": [1, 1, 1], "ncore": 1, "npar": None, "fmax_eV_A": FMAX,
        "uncertainty_threshold_eV": UNC, "cache_rmsd_A": 0.8,
        "mace_model": model, "mace_device": device, "algo": calc.string_params["algo"],
        "luse_vdw": bool(calc.bool_params["luse_vdw"]),
        "input_sha256": {name: file_hash(inputs / name)
                         for name in ("initial.traj", "final.traj", "INCAR", "KPOINTS")},
    }
    Path("run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    mace = MACEBaselineCalculator(model_path=model, device=device, default_dtype="float32")
    # The Young implementation uses scalar springs and climb=True internally.
    # The same constructor call selects uniform springs on newer versions.
    neb = MLNEB(start=initial, end=final, ase_calc=calc, n_images=N_IMAGES,
                interpolation="idpp", mic=True, restart=False, use_chgcar=reuse,
                wf_dir="saved_wavefunctions", wf_threshold=0.8, mlp_calculator=mace,
                delta=True, gp_mode="kinetsight", gp_force_mode="analytic",
                gp_optimizer="scipy_lbfgsb", gp_optimizer_max_iter=None,
                gp_max_cg_iterations=None)
    if getattr(neb, "spring_mode", "uniform") != "uniform" or len(neb.list_targets) != 2:
        raise RuntimeError("Expected uniform springs and exactly two endpoint training labels")
    neb.run(fmax=FMAX, unc_convergence=UNC, steps=None, trajectory="ML-NEB.traj",
            acquisition="uncertainty_then_ucb", diagnostics=True)
    wall = time.perf_counter() - started

    # Both KinetSight versions write this file exclusively in the convergence branch.
    path = read("ML-NEB.traj", ":")
    if len(path) != N_IMAGES or neb.max_abs_forces > FMAX:
        raise RuntimeError("KinetSight did not save a converged nine-image path")
    for image, endpoint in ((path[0], initial), (path[-1], final)):
        if not np.array_equal(image.numbers, endpoint.numbers) or not np.allclose(
            image.positions, endpoint.positions, rtol=0, atol=1e-8
        ):
            raise RuntimeError("Saved path endpoints disagree with the inputs")
    energies = np.array([image.get_potential_energy() for image in path])
    unverified = {key for note in calc.audit_notes for key in note["unverified"]}
    result = {
        **config, "converged": True, "path_wall_s": wall,
        "dft_calls": calc.calls, "cache_hits": calc.hits, "atomic_starts": calc.atomic,
        "unknown_density_calls": calc.calls - calc.hits - calc.atomic,
        "scf_steps": None if "scf_steps" in unverified else calc.scf_steps,
        "vasp_elapsed_s": None if "vasp_elapsed_s" in unverified else calc.vasp_elapsed,
        "audit_notes": calc.audit_notes,
        "endpoint_labels": 2, "mlneb_iterations": neb.iter,
        "final_dft_fmax_eV_A": float(neb.max_abs_forces),
        "final_fit_max_2sigma_eV": float(np.max(neb.uncertainty_path[1:-1])),
        "forward_barrier_eV": float(energies.max() - energies[0]),
        "reaction_energy_eV": float(energies[-1] - energies[0]),
    }
    Path("result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
