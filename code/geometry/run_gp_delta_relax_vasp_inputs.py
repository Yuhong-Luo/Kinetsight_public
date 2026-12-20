#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
from itertools import count
from pathlib import Path

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.singlepoint import SinglePointCalculator
from ase.geometry import find_mic
from ase.io import read, write
from ase.io.formats import UnknownFileTypeError
from ase.optimize import FIRE
from ase.optimize.sciopt import OptimizerConvergenceError, SciPyFminCG

from KinetSight.optimize import (
    DampedPotentiostatConfig,
    DampedPotentiostatController,
    MACEBaselineCalculator,
    parse_vasp_constant_potential_outcar,
    train_cell_aware_gp,
)
from KinetSight.optimize.mlneb import _DeltaASECalc
from KinetSight.optimize.gp_coordinates import free_dofs

from gp_delta_active_utils import (
    RejectFallbackState,
    atoms_rmsd,
    choose_fallback_anchor,
    clip_positions,
    free_fmax,
    min_positions_rmsd,
    select_novel_path_frame,
    select_uncertain_path_frame,
)


ROOT = Path.cwd()
DFT_ROOT = ROOT / "dft_steps"
DFT_ROOT.mkdir(exist_ok=True)

ACTIVE_MODE = os.environ.get("ACTIVE_MODE", "restart_checkpoint")
TRUE_FMAX = float(os.environ.get("TRUE_FMAX", "0.02"))
CHECKPOINT_FACTOR = float(os.environ.get("CHECKPOINT_FACTOR", "2.0"))
CHECKPOINT_FMAX = CHECKPOINT_FACTOR * TRUE_FMAX
MAX_DFT_STEPS = int(os.environ.get("MAX_DFT_STEPS", "0"))
REJECT_FALLBACK_PATIENCE = int(os.environ.get("REJECT_FALLBACK_PATIENCE", "2"))
DFT_FALLBACK_STEPS = int(os.environ.get("DFT_FALLBACK_STEPS", "3"))
SURR_FMAX = float(os.environ.get("SURR_FMAX", "0.01"))
SURR_STEPS = int(os.environ.get("SURR_STEPS", "80"))
UNC_THRESHOLD = float(os.environ.get("UNC_THRESHOLD", "0.08"))
FORCE_UNC_THRESHOLD = float(os.environ.get("FORCE_UNC_THRESHOLD", "0.08"))
DUPLICATE_RMSD = float(os.environ.get("DUPLICATE_RMSD", "1e-3"))
PATH_REPAIR_DUPLICATE_RMSD = float(os.environ.get("PATH_REPAIR_DUPLICATE_RMSD", "0.003"))
IMPROVE_TOL = float(os.environ.get("IMPROVE_TOL", "1e-4"))
REJECT_SHRINK = float(os.environ.get("REJECT_SHRINK", "0.5"))
MIN_MAXSTEP = float(os.environ.get("MIN_SURR_MAXSTEP", "0.01"))
MAXSTEP = float(os.environ.get("SURR_MAXSTEP", "0.04"))
MAX_FREE_ATOM_DISPLACEMENT = float(
    os.environ.get("MAX_FREE_ATOM_DISPLACEMENT", "0.12")
)
SURR_OPTIMIZER = os.environ.get("SURR_OPTIMIZER", "fire").strip().lower()
if SURR_OPTIMIZER not in {"fire", "cg"}:
    raise ValueError(f"Unknown SURR_OPTIMIZER={SURR_OPTIMIZER!r}; use 'fire' or 'cg'")
MACE_MODEL = os.environ.get("MACE_MODEL_PATH", "mace-mpa-0-medium.model")
MACE_DEVICE = os.environ.get("MACE_DEVICE", "cpu")
MACE_DTYPE = os.environ.get("MACE_DTYPE", "float32")


def command() -> list[str]:
    value = os.environ.get("ASE_VASP_COMMAND") or os.environ.get("VASP_COMMAND")
    if not value:
        raise RuntimeError("ASE_VASP_COMMAND or VASP_COMMAND must be set")
    return shlex.split(value)


def bool_env(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def read_incar(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(path)
    return path.read_text().splitlines()


def incar_value(path: Path, tag: str) -> float | None:
    if not path.exists():
        return None
    match = re.search(
        rf"^\s*{re.escape(tag)}\s*=\s*([-+0-9.eE]+)",
        path.read_text(),
        re.IGNORECASE | re.MULTILINE,
    )
    return None if match is None else float(match.group(1))


def write_singlepoint_incar(src: Path, dst: Path, overrides: dict[str, object]) -> None:
    lines = read_incar(src)
    normalized = {key.upper(): value for key, value in overrides.items()}
    skip = set(normalized)
    skip.update({"KPAR", "NCORE"})
    written: set[str] = set()
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            out.append(line)
            continue
        key = stripped.split("=", 1)[0].strip().upper()
        if key in skip:
            if key in normalized and key not in written:
                out.append(f"{key} = {normalized[key]}")
                written.add(key)
            continue
        out.append(line)
    for key, value in normalized.items():
        if key not in written:
            out.append(f"{key} = {value}")
    dst.write_text("\n".join(out) + "\n")


CP_ENABLED = bool_env(
    "CONSTANT_POTENTIAL", incar_value(ROOT / "INCAR", "EFERMI_ref") is not None
)
ENERGY_ACCEPTANCE = (SURR_OPTIMIZER == "cg" and not CP_ENABLED
                     and bool_env("CG_ENERGY_ACCEPTANCE", True))
ENERGY_DECREASE_MIN = 1e-5  # eV; distinguish progress from numerical noise.
ARMIJO_C1 = 0.01
CP_VOLTAGE_TOL = float(os.environ.get("CP_VOLTAGE_TOL", "0.02"))
CP_MAX_ITERATIONS = int(os.environ.get("CP_MAX_ITERATIONS", "8"))
CP_DAMPING = float(os.environ.get("CP_DAMPING", "0.7"))
CP_MAX_DELTA_NE = float(os.environ.get("CP_MAX_DELTA_NE", "0.25"))
CP_CAPACITANCE = float(os.environ.get("CP_CAPACITANCE", "1.0"))
CP_STATE = ROOT / "constant_potential_state.json"
RESTART_CHGCAR = ROOT / "restart_CHGCAR"


def load_cp_state() -> dict[str, object]:
    if CP_STATE.exists():
        return json.loads(CP_STATE.read_text())
    nelect = incar_value(ROOT / "INCAR", "NELECT")
    return {} if nelect is None else {"next_nelect": nelect}


def cp_history_fields(atoms) -> dict[str, object]:
    return {
        key: atoms.info[key]
        for key in (
            "canonical_energy",
            "grand_energy_shifted",
            "nelect",
            "efermi",
            "efermi_ref",
            "voltage_error",
            "cp_iterations",
            "capacitance",
            "damping",
            "max_delta_ne",
            "oscillation_detected",
        )
        if key in atoms.info
    }


def shifted_grand_energy(energy, chemical_potential, nelect, reference_nelect):
    return float(energy) - float(chemical_potential) * (
        float(nelect) - float(reference_nelect)
    )


def voltage_converged(atoms) -> bool:
    return not CP_ENABLED or abs(float(atoms.info.get("voltage_error", np.inf))) <= CP_VOLTAGE_TOL


def true_converged(atoms) -> bool:
    return free_fmax(atoms) <= TRUE_FMAX and voltage_converged(atoms)


def read_structure(path: str | Path):
    """Read an ASE-supported structure, falling back to VASP for extensionless POSCARs."""
    path = Path(path)
    try:
        return read(path)
    except UnknownFileTypeError:
        return read(path, format="vasp")


VASP_FATAL_MARKERS = (
    "Error EDDDAV",
    "Call to ZHEGV failed",
    "BRMIX: very serious problems",
    "VERY BAD NEWS",
    "internal error in subroutine",
    "ZBRENT: fatal error",
)


def validate_vasp_output(workdir: str | Path) -> None:
    """Reject VASP runs that returned zero despite a fatal or incomplete OUTCAR."""
    workdir = Path(workdir)
    outcar = workdir / "OUTCAR"
    if not outcar.is_file() or outcar.stat().st_size == 0:
        raise RuntimeError(f"VASP produced no usable OUTCAR in {workdir}")

    text = outcar.read_text(errors="ignore")
    for line in reversed(text.splitlines()):
        if any(marker.lower() in line.lower() for marker in VASP_FATAL_MARKERS):
            raise RuntimeError(f"VASP fatal error in {workdir}: {line.strip()}")
    if "General timing and accounting" not in text:
        raise RuntimeError(f"VASP OUTCAR is incomplete in {workdir}")
    if "TOTAL-FORCE (eV/Angst)" not in text:
        raise RuntimeError(f"VASP OUTCAR contains no complete force block in {workdir}")
    if ENERGY_ACCEPTANCE and text.count("aborting loop because EDIFF is reached") < text.count("TOTAL-FORCE (eV/Angst)"):
        raise RuntimeError(f"VASP SCF convergence not confirmed in {workdir}")

    # ASE checks CONTCAR before POSCAR when reading OUTCAR constraints.  VASP can
    # leave a zero-byte CONTCAR, which masks the real result with a scaling-factor
    # parse error.  Removing only the empty file makes ASE fall back to POSCAR.
    contcar = workdir / "CONTCAR"
    if contcar.is_file() and contcar.stat().st_size == 0:
        contcar.unlink()


class VaspInputSinglePointCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, run_root: str | Path = DFT_ROOT, *, relax: bool = False, nsw: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.run_root = Path(run_root)
        self.run_root.mkdir(parents=True, exist_ok=True)
        self.relax = bool(relax)
        self.nsw = int(nsw)
        self.counter = 0
        self.cp_result: dict[str, object] = {}
        self.evaluated_atoms = None
        self.evaluated_images = []
        self.evaluation_history = []
        self.dft_calls = 0
        self.vasp_runs = 0
        self.charge_single_points = 0
        self.ionic_force_evaluations = 0

    @staticmethod
    def _archive_failed_attempt(workdir: Path, attempt: int, error: Exception) -> None:
        archive = workdir / f"failed_scf_attempt_{attempt}"
        archive.mkdir(exist_ok=False)
        for name in ("INCAR", "POSCAR"):
            if (workdir / name).exists():
                shutil.copy2(workdir / name, archive / name)
        for name in (
            "OUTCAR", "OSZICAR", "vasprun.xml", "vasp.out", "vasp.err",
            "CONTCAR", "CHG", "CHGCAR", "WAVECAR", "DOSCAR", "EIGENVAL",
            "IBZKPT", "PCDAT", "PROCAR", "REPORT", "XDATCAR",
        ):
            if (workdir / name).exists():
                shutil.move(workdir / name, archive / name)
        (archive / "retry_reason.txt").write_text(f"{type(error).__name__}: {error}\n")

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.cp_result = {}
        workdir = self.run_root / f"eval_{self.counter:05d}"
        self.counter += 1
        workdir.mkdir(parents=True, exist_ok=True)

        for name in ("KPOINTS", "POTCAR"):
            shutil.copy2(ROOT / name, workdir / name)
        if (ROOT / "vdw_kernel.bindat").exists():
            shutil.copy2(ROOT / "vdw_kernel.bindat", workdir / "vdw_kernel.bindat")
        restart_chgcar = RESTART_CHGCAR if RESTART_CHGCAR.exists() else ROOT / "CHGCAR"
        copied_chgcar = bool_env("GP_DELTA_COPY_CHGCAR", True) and restart_chgcar.exists()
        if copied_chgcar:
            shutil.copy2(restart_chgcar, workdir / "CHGCAR")

        write(workdir / "POSCAR", self.atoms, format="vasp", vasp5=True, direct=True, sort=False)

        base_overrides: dict[str, object] = {
            "NSW": self.nsw if self.relax else 0,
            "IBRION": 2 if self.relax else -1,
            "ICHARG": int(os.environ.get("VASP_ICHARG", "1" if copied_chgcar else "2")),
            "LCHARG": ".TRUE." if CP_ENABLED else ".FALSE.",
            "LWAVE": ".FALSE.",
        }
        retry_overrides = {
            "ALGO": os.environ.get("VASP_RETRY_ALGO", "Normal"),
            "NELM": int(os.environ.get("VASP_RETRY_NELM", "160")),
            "NELMDL": int(os.environ.get("VASP_RETRY_NELMDL", "-5")),
            "ISTART": 0,
            "ICHARG": 2,
            "AMIX": float(os.environ.get("VASP_RETRY_AMIX", "0.2")),
            "BMIX": float(os.environ.get("VASP_RETRY_BMIX", "0.0001")),
            "AMIX_MAG": float(os.environ.get("VASP_RETRY_AMIX_MAG", "0.8")),
            "BMIX_MAG": float(os.environ.get("VASP_RETRY_BMIX_MAG", "0.0001")),
        }
        max_attempts = max(1, int(os.environ.get("VASP_SCF_MAX_ATTEMPTS", "2")))
        force_limit = float(os.environ.get("VASP_RESULT_FORCE_LIMIT", "100.0"))
        last_error: Exception | None = None
        cp_records = []
        cp_state = load_cp_state() if CP_ENABLED else {}
        potentiostat = DampedPotentiostatController(
            DampedPotentiostatConfig(
                initial_damping=CP_DAMPING,
                initial_max_delta_ne=CP_MAX_DELTA_NE,
                fallback_capacitance=CP_CAPACITANCE,
                voltage_tolerance=CP_VOLTAGE_TOL,
            )
        ) if CP_ENABLED else None
        nelect = cp_state.get("next_nelect")
        reference_nelect = cp_state.get("reference_nelect")
        model_energy = None
        successful_force_calls = 0
        for cp_iteration in range(CP_MAX_ITERATIONS if CP_ENABLED else 1):
            for attempt in range(1, max_attempts + 1):
                overrides = dict(base_overrides)
                if (workdir / "CHGCAR").exists():
                    overrides["ICHARG"] = 1
                if nelect is not None:
                    overrides["NELECT"] = f"{nelect:.8f}"
                if attempt > 1:
                    overrides.update(retry_overrides)
                write_singlepoint_incar(ROOT / "INCAR", workdir / "INCAR", overrides)
                try:
                    with open(workdir / "vasp.out", "w") as stdout, open(workdir / "vasp.err", "w") as stderr:
                        self.vasp_runs += 1
                        subprocess.run(command(), cwd=workdir, check=True, stdout=stdout, stderr=stderr)
                    validate_vasp_output(workdir)
                    ionic_images = read(workdir / "OUTCAR", index=":")
                    if not isinstance(ionic_images, list):
                        ionic_images = [ionic_images]
                    result = ionic_images[-1]
                    successful_force_calls += len(ionic_images)
                    energy = float(result.get_potential_energy(force_consistent=ENERGY_ACCEPTANCE))
                    forces = np.asarray(result.get_forces(apply_constraint=False), dtype=float)
                    max_force = float(np.linalg.norm(forces, axis=1).max(initial=0.0))
                    if not np.isfinite(energy) or not np.isfinite(forces).all():
                        raise ValueError("VASP returned a non-finite energy or force")
                    if max_force > force_limit:
                        raise ValueError(
                            f"VASP result rejected: max force {max_force:.6f} eV/Ang "
                            f"exceeds VASP_RESULT_FORCE_LIMIT={force_limit:.6f}"
                        )
                    break
                except Exception as error:
                    last_error = error
                    if attempt >= max_attempts:
                        raise RuntimeError(
                            f"VASP evaluation failed after {max_attempts} attempt(s) in {workdir}"
                        ) from error
                    self._archive_failed_attempt(
                        workdir, cp_iteration * max_attempts + attempt, error
                    )
                    print(
                        f"VASP attempt {attempt} failed in {workdir}: {error}; "
                        "retrying the same geometry with conservative SCF settings",
                        flush=True,
                    )
            else:
                raise RuntimeError(f"VASP evaluation failed in {workdir}") from last_error

            if not CP_ENABLED:
                break

            parsed = parse_vasp_constant_potential_outcar(workdir / "OUTCAR")
            if not parsed:
                raise RuntimeError(f"No E-fermi/NELECT diagnostics found in {workdir}/OUTCAR")
            record = parsed[-1]
            cp_records.append(record)
            self.charge_single_points += 1
            proposal = potentiostat.update(record)
            nelect = float(record.electron_number)
            if reference_nelect is None:
                reference_nelect = nelect
            model_energy = shifted_grand_energy(
                energy, record.efermi_ref, nelect, reference_nelect
            )
            cp_entry = {
                "iteration": cp_iteration,
                "canonical_energy": energy,
                "grand_energy_shifted": model_energy,
                "fmax": max_force,
                "nelect": nelect,
                "efermi": float(record.efermi),
                "efermi_ref": float(record.efermi_ref),
                "voltage_error": float(record.voltage_error),
                "capacitance": float(proposal.capacitance),
                "damping": float(proposal.damping),
                "max_delta_ne": float(proposal.max_delta_ne),
                "oscillation_detected": bool(proposal.oscillation_detected),
            }
            evaluated_cp = result.copy()
            evaluated_cp.info.update(cp_entry)
            evaluated_cp.calc = SinglePointCalculator(
                evaluated_cp, energy=model_energy, forces=forces
            )
            write(workdir / f"cp_iter_{cp_iteration:03d}.traj", evaluated_cp)
            (workdir / "cp_iterations.json").write_text(
                json.dumps(
                    [
                        {
                            "iteration": i,
                            "canonical_energy": float(item.energy),
                            "nelect": float(item.electron_number),
                            "efermi": float(item.efermi),
                            "efermi_ref": float(item.efermi_ref),
                            "voltage_error": float(item.voltage_error),
                        }
                        for i, item in enumerate(cp_records)
                    ],
                    indent=2,
                )
            )
            if abs(record.voltage_error) <= CP_VOLTAGE_TOL:
                self.cp_result = {**cp_entry, "cp_iterations": len(cp_records)}
                CP_STATE.write_text(
                    json.dumps(
                        {
                            "next_nelect": nelect,
                            "reference_nelect": reference_nelect,
                            **self.cp_result,
                        },
                        indent=2,
                    )
                )
                if (workdir / "CHGCAR").exists():
                    shutil.copy2(workdir / "CHGCAR", RESTART_CHGCAR)
                break

            nelect = float(proposal.next_nelect)
            CP_STATE.write_text(
                json.dumps(
                    {
                        "next_nelect": nelect,
                        "reference_nelect": reference_nelect,
                        **cp_entry,
                        "cp_iterations": len(cp_records),
                    },
                    indent=2,
                )
            )
            print(
                f"constant-potential {cp_iteration}: dU={record.voltage_error:.6f} V "
                f"NELECT={record.electron_number:.8f} -> {nelect:.8f} "
                f"damping={proposal.damping:.4f} ({proposal.reason})",
                flush=True,
            )
        else:
            raise RuntimeError(
                f"Constant-potential loop did not reach {CP_VOLTAGE_TOL:.6f} V "
                f"in {CP_MAX_ITERATIONS} single points"
            )

        if model_energy is None:
            model_energy = energy
        evaluated = result.copy()
        evaluated.info.update(self.cp_result)
        evaluated.info["energy_kind"] = "TOTEN" if ENERGY_ACCEPTANCE else "legacy"
        evaluated.info["vasp_energy_sigma0"] = float(result.get_potential_energy())
        evaluated.info.update({
            "dft_calls": successful_force_calls,
            "vasp_runs": self.vasp_runs,
            "charge_single_points": len(cp_records),
            "ionic_force_evaluations": successful_force_calls,
        })
        evaluated.calc = SinglePointCalculator(
            evaluated, energy=model_energy, forces=forces
        )
        if self.relax and not CP_ENABLED:
            self.evaluated_images = []
            for image in ionic_images:
                image_energy = float(image.get_potential_energy(force_consistent=ENERGY_ACCEPTANCE))
                image_forces = np.asarray(
                    image.get_forces(apply_constraint=False), dtype=float
                )
                frozen = image.copy()
                frozen.info["energy_kind"] = "TOTEN" if ENERGY_ACCEPTANCE else "legacy"
                frozen.info["vasp_energy_sigma0"] = float(image.get_potential_energy())
                frozen.calc = SinglePointCalculator(
                    frozen, energy=image_energy, forces=image_forces
                )
                self.evaluated_images.append(frozen)
            self.evaluated_images[-1] = evaluated
        else:
            self.evaluated_images = [evaluated]
        self.evaluation_history.append(evaluated)
        self.evaluated_atoms = evaluated
        self.ionic_force_evaluations += successful_force_calls
        self.dft_calls = self.ionic_force_evaluations
        self.results = {"energy": model_energy, "forces": forces}
        write(workdir / "evaluated.traj", evaluated)
        for name in ("CHGCAR", "WAVECAR"):
            path = workdir / name
            if path.exists():
                path.unlink()


def evaluate_true(atoms, step):
    work = atoms.copy()
    calculator = VaspInputSinglePointCalculator(DFT_ROOT / f"step_{step:04d}")
    work.calc = calculator
    energy = float(work.get_potential_energy())
    forces = np.asarray(work.get_forces(), dtype=float)
    evaluated = calculator.evaluated_atoms.copy()
    evaluated.calc = SinglePointCalculator(evaluated, energy=energy, forces=forces)
    evaluated.info.update({
        "dft_calls": calculator.dft_calls,
        "vasp_runs": calculator.vasp_runs,
        "charge_single_points": calculator.charge_single_points,
        "ionic_force_evaluations": calculator.ionic_force_evaluations,
        "geometry_queries": 1,
    })
    write(ROOT / f"true_step_{step:04d}.traj", evaluated)
    return evaluated


def run_dft_fallback_relax(atoms, step, anchor_label, nsw=None):
    fallback_steps = DFT_FALLBACK_STEPS if nsw is None else int(nsw)
    work = atoms.copy()
    calculator = VaspInputSinglePointCalculator(
        ROOT / "dft_fallback_steps" / f"step_{step:04d}",
        relax=not CP_ENABLED,
        nsw=fallback_steps if not CP_ENABLED else 0,
    )
    work.calc = calculator
    if CP_ENABLED and fallback_steps > 1:
        FIRE(
            work,
            maxstep=MAXSTEP,
            trajectory=str(ROOT / f"dft_fallback_ase_step_{step:04d}.traj"),
            logfile=str(ROOT / f"dft_fallback_ase_step_{step:04d}.log"),
        ).run(fmax=0.0, steps=fallback_steps - 1)
    energy = float(work.get_potential_energy())
    forces = np.asarray(work.get_forces(), dtype=float)
    relaxed = calculator.evaluated_atoms.copy()
    relaxed.calc = SinglePointCalculator(relaxed, energy=energy, forces=forces)
    if CP_ENABLED:
        ionic_images = [*calculator.evaluation_history[:-1], relaxed]
    else:
        ionic_images = [*calculator.evaluated_images[:-1], relaxed]
    write(ROOT / f"dft_fallback_step_{step:04d}.traj", relaxed)
    write(ROOT / f"dft_fallback_path_step_{step:04d}.traj", ionic_images)
    return {
        "dft_step": step,
        "true_energy": energy,
        "true_fmax": free_fmax(relaxed),
        "reason": "reject_triggered_dft_fallback",
        "fallback_anchor": anchor_label,
        "fallback_steps": fallback_steps,
        "fallback_ionic_steps_actual": len(ionic_images),
        "dft_call_increment": calculator.dft_calls,
        "geometry_query_increment": len(ionic_images),
        "vasp_run_increment": getattr(calculator, "vasp_runs", calculator.dft_calls),
        "charge_single_point_increment": getattr(calculator, "charge_single_points", 0),
        "ionic_force_evaluation_increment": getattr(
            calculator, "ionic_force_evaluations", calculator.dft_calls
        ),
        **cp_history_fields(relaxed),
    }, relaxed, ionic_images


def residual_images(true_images, mlp_calc):
    residuals = []
    for atoms in true_images:
        mlp_atoms = atoms.copy()
        mlp_atoms.calc = mlp_calc
        e_mlp = float(mlp_atoms.get_potential_energy())
        f_mlp = np.asarray(mlp_atoms.get_forces(), dtype=float)
        e_true = float(atoms.get_potential_energy())
        f_true = np.asarray(atoms.get_forces(), dtype=float)
        res = atoms.copy()
        res.calc = SinglePointCalculator(res, energy=e_true - e_mlp, forces=f_true - f_mlp)
        residuals.append(res)
    return residuals


class UncertaintyStop(RuntimeError):
    pass


def trust_radius_for(fmax_value):
    if fmax_value > 0.2:
        return float(os.environ.get("TRUST_RMSD_HIGH", "0.25"))
    if fmax_value > 0.08:
        return float(os.environ.get("TRUST_RMSD_MID", "0.08"))
    if fmax_value > CHECKPOINT_FMAX:
        return float(os.environ.get("TRUST_RMSD_LOW", "0.04"))
    return float(os.environ.get("TRUST_RMSD_POLISH", "0.015"))


def effective_trust_radius(fmax_value, maxstep):
    radius = trust_radius_for(fmax_value)
    if SURR_OPTIMIZER == "cg":
        radius *= min(1.0, maxstep / MAXSTEP)
    return radius


def clip_to_trust_radius(
    start,
    candidate,
    radius,
    dof_indices=None,
    max_atom_displacement=None,
):
    positions, distance, clipped = clip_positions(
        start.get_positions(),
        candidate.get_positions(),
        radius,
        dof_indices,
        max_atom_displacement,
        start.cell,
        start.pbc,
    )
    if not clipped:
        return candidate, distance, False
    clipped = start.copy()
    clipped.set_positions(positions)
    return clipped, distance, True


def surrogate_relax(start, mlp_calc, gp_calc, step, maxstep):
    atoms = start.copy()
    calc = _DeltaASECalc(gp_calc, mlp_calc)
    atoms.calc = calc
    records = []
    path_frames = []

    def monitor():
        energy = float(atoms.get_potential_energy())
        fmax_value = free_fmax(atoms)
        unc = float(calc.results.get("uncertainty", 0.0))
        force_unc = float(calc.results.get("force_uncertainty", 0.0))
        records.append({
            "surrogate_step": len(records),
            "energy": energy,
            "fmax": fmax_value,
            "uncertainty": unc,
            "force_uncertainty": force_unc,
        })
        path_frames.append({
            "positions": atoms.get_positions().copy(),
            "energy": energy,
            "fmax": fmax_value,
            "uncertainty": unc,
            "force_uncertainty": force_unc,
        })
        print(
            f"surrogate {step}.{len(records)-1}: E={energy:.8f} "
            f"fmax={fmax_value:.5f} uncE={unc:.5f} uncF={force_unc:.5f}",
            flush=True,
        )
        if len(records) > 1 and force_unc > FORCE_UNC_THRESHOLD:
            raise UncertaintyStop(
                f"force_uncertainty {force_unc:.6f} > {FORCE_UNC_THRESHOLD:.6f}"
            )
        if len(records) > 1 and unc > UNC_THRESHOLD:
            raise UncertaintyStop(f"uncertainty {unc:.6f} > {UNC_THRESHOLD:.6f}")

    optimizer_kwargs = {
        "trajectory": str(ROOT / f"surrogate_step_{step:04d}.traj"),
        "logfile": str(ROOT / f"surrogate_step_{step:04d}.log"),
    }
    if SURR_OPTIMIZER == "fire":
        opt = FIRE(atoms, maxstep=maxstep, **optimizer_kwargs)
    else:
        opt = SciPyFminCG(
            atoms,
            alpha=float(os.environ.get("SURR_CG_ALPHA", "70.0")),
            callback_always=False,
            **optimizer_kwargs,
        )
    opt.attach(monitor, interval=1)
    stop_reason = "surrogate_converged_or_max_steps"
    try:
        opt.run(fmax=SURR_FMAX, steps=SURR_STEPS)
    except UncertaintyStop as exc:
        stop_reason = str(exc)
    except OptimizerConvergenceError as exc:
        stop_reason = f"cg_precision_loss: {exc}"
    atoms.calc = None
    write(ROOT / f"candidate_step_{step:04d}.traj", atoms)
    return atoms, stop_reason, records, path_frames


def choose_start(mode, initial, current, checkpoint):
    if ENERGY_ACCEPTANCE:
        return current, "energy_accepted_current"
    if mode in {"reject_trust", "path_repair"}:
        return current, "current"
    if mode in {"restart_checkpoint", "restart_dft_tail"}:
        if checkpoint is not None:
            return checkpoint, "checkpoint_2xfmax"
        return initial, "initial"
    raise ValueError(f"Unknown ACTIVE_MODE={mode!r}")


def should_advance_current(improved_current):
    return improved_current


def energy_step_acceptance(current, candidate, *, short_step=True):
    """DFT sufficient descent for local trials; energy descent for curved fallback paths."""
    delta = find_mic(candidate.positions-current.positions, current.cell, current.pbc)[0]
    feasible = current.copy()
    feasible.set_positions(current.positions+delta)
    constrained = np.allclose(feasible.positions-current.positions, delta, atol=1e-8, rtol=0)
    directional = float(np.sum(current.get_forces()*delta))
    drop = float(current.get_potential_energy()-candidate.get_potential_energy())
    max_move = float(np.linalg.norm(delta, axis=1).max())
    accepted = constrained and np.isfinite([drop, directional, max_move]).all()
    accepted = accepted and drop >= ENERGY_DECREASE_MIN
    if short_step:
        accepted = accepted and directional > 0 and drop >= ARMIJO_C1*directional
    return dict(accepted=bool(accepted), actual_energy_drop=drop,
                directional_energy_drop=directional, max_atom_move=max_move)


def use_path_repair(
    mode, history, candidate, true_images, dof_indices=None
):
    if mode != "path_repair":
        return False, ""
    if history and history[-1].get("accepted") is False:
        return True, "previous_rejected"
    existing_positions = [img.get_positions() for img in true_images]
    min_rmsd = min_positions_rmsd(
        candidate.get_positions(), existing_positions, dof_indices,
        candidate.cell, candidate.pbc,
    )
    if min_rmsd < PATH_REPAIR_DUPLICATE_RMSD:
        return True, f"near_previous_query_rmsd={min_rmsd:.6g}"
    return False, ""


def main():
    initial = read_structure(os.environ.get("INITIAL_POSCAR", "POSCAR"))
    free_dof_indices = free_dofs(initial) if initial.constraints else None
    mlp_calc = MACEBaselineCalculator(model_path=MACE_MODEL, device=MACE_DEVICE, default_dtype=MACE_DTYPE)
    true_images = []
    history = []

    first = evaluate_true(initial, 0)
    true_images.append(first)
    initial = first
    current = first
    best = first
    best_fmax = free_fmax(first)
    checkpoint = None
    checkpoint_fmax = None
    maxstep = MAXSTEP
    reject_state = RejectFallbackState(REJECT_FALLBACK_PATIENCE)
    dft_calls = int(first.info.get("dft_calls", 1))
    geometry_queries = 1
    vasp_runs = int(first.info.get("vasp_runs", dft_calls))
    charge_single_points = int(first.info.get("charge_single_points", 0))
    ionic_force_evaluations = int(first.info.get("ionic_force_evaluations", dft_calls))

    history.append({
        "dft_step": 0,
        "true_energy": float(first.get_potential_energy()),
        "true_fmax": best_fmax,
        "reason": "initial",
        "mode": ACTIVE_MODE,
        "surrogate_optimizer": SURR_OPTIMIZER,
        "acceptance_policy": "energy_armijo" if ENERGY_ACCEPTANCE else "force",
        "energy_kind": "TOTEN" if ENERGY_ACCEPTANCE else "legacy",
        "dft_calls": dft_calls,
        "geometry_queries": geometry_queries,
        "vasp_runs": vasp_runs,
        "charge_single_points": charge_single_points,
        "ionic_force_evaluations": ionic_force_evaluations,
        **cp_history_fields(first),
    })
    write(ROOT / "best_true.traj", best)
    if CP_ENABLED:
        write(ROOT / "best_cp.traj", best)
    print(f"DFT 0: E={history[-1]['true_energy']:.8f} fmax={best_fmax:.5f}", flush=True)

    final = current
    fallback_tail = None

    def apply_dft_fallback(step, trigger, candidate_rmsd=None):
        nonlocal current, best, best_fmax, checkpoint, checkpoint_fmax
        nonlocal final, maxstep, dft_calls, geometry_queries
        nonlocal vasp_runs, charge_single_points, ionic_force_evaluations
        nonlocal fallback_tail

        anchor, anchor_label = choose_fallback_anchor(
            initial, best, checkpoint, fallback_tail
        )
        if ENERGY_ACCEPTANCE:
            anchor, anchor_label = current, "energy_accepted_current"
        fallback_steps = (
            DFT_FALLBACK_STEPS
            if MAX_DFT_STEPS <= 0
            else min(DFT_FALLBACK_STEPS, MAX_DFT_STEPS - geometry_queries)
        )
        fallback_entry, evaluated, ionic_images = run_dft_fallback_relax(
            anchor,
            step,
            anchor_label,
            nsw=fallback_steps,
        )
        fallback_tail = evaluated
        known_positions = [image.get_positions() for image in true_images]
        new_training_images = 0
        for image in ionic_images:
            if min_positions_rmsd(
                image.get_positions(), known_positions, free_dof_indices,
                image.cell, image.pbc,
            ) < 1e-5:
                continue
            true_images.append(image)
            known_positions.append(image.get_positions())
            new_training_images += 1
        dft_calls += int(fallback_entry["dft_call_increment"])
        geometry_queries += int(
            fallback_entry.get("geometry_query_increment", len(ionic_images))
        )
        vasp_runs += int(
            fallback_entry.get("vasp_run_increment", fallback_entry["dft_call_increment"])
        )
        charge_single_points += int(fallback_entry.get("charge_single_point_increment", 0))
        ionic_force_evaluations += int(
            fallback_entry.get(
                "ionic_force_evaluation_increment", fallback_entry["dft_call_increment"]
            )
        )
        evaluated_fmax = float(fallback_entry["true_fmax"])
        fallback_best = min(ionic_images, key=free_fmax)
        fallback_best_fmax = free_fmax(fallback_best)
        improved_best = fallback_best_fmax < best_fmax - IMPROVE_TOL
        improved_current = fallback_best_fmax < free_fmax(current) - IMPROVE_TOL
        accepted = should_advance_current(improved_current)
        advance = fallback_best
        acceptance_details = {}
        if ENERGY_ACCEPTANCE:
            advance = min(ionic_images, key=lambda a: a.get_potential_energy())
            acceptance_details = energy_step_acceptance(current, advance, short_step=False)
            accepted = acceptance_details["accepted"]

        if improved_best:
            best = fallback_best
            best_fmax = fallback_best_fmax
            write(ROOT / "best_true.traj", best)
            if CP_ENABLED:
                write(ROOT / "best_cp.traj", best)
        if fallback_best_fmax <= CHECKPOINT_FMAX and (
            checkpoint_fmax is None or fallback_best_fmax < checkpoint_fmax
        ):
            checkpoint = fallback_best
            checkpoint_fmax = fallback_best_fmax
            write(ROOT / "checkpoint_2xfmax.traj", checkpoint)
        if accepted:
            current = advance
            final = current
        else:
            final = best

        fallback_entry.update({
            **acceptance_details,
            "current_fmax": free_fmax(current),
            "current_energy": float(current.get_potential_energy()),
            "reason": f"{trigger}_triggered_dft_fallback",
            "accepted": accepted,
            "improved_current": improved_current,
            "improved_best": improved_best,
            "best_fmax": best_fmax,
            "fallback_best_fmax": fallback_best_fmax,
            "checkpoint_fmax": checkpoint_fmax,
            "consecutive_rejects_before_fallback": reject_state.consecutive_rejects,
            "dft_calls": dft_calls,
            "geometry_queries": geometry_queries,
            "vasp_runs": vasp_runs,
            "charge_single_points": charge_single_points,
            "ionic_force_evaluations": ionic_force_evaluations,
            "new_training_images": new_training_images,
        })
        if candidate_rmsd is not None:
            fallback_entry["candidate_rmsd_from_start"] = candidate_rmsd
        if accepted:
            reject_state.reset_after_fallback()
            maxstep = MAXSTEP
        else:
            reject_state.reset_after_fallback()
            fallback_entry["stalled"] = new_training_images == 0
        history.append(fallback_entry)
        write(ROOT / "current_true.traj", current)
        write(ROOT / "true_path.traj", true_images)
        (ROOT / "history.json").write_text(json.dumps(history, indent=2))
        print(
            f"DFT fallback {step}: trigger={trigger} anchor={anchor_label} "
            f"E={fallback_entry['true_energy']:.8f} fmax={evaluated_fmax:.5f} "
            f"accepted={accepted} best={best_fmax:.5f}",
            flush=True,
        )
        return accepted or new_training_images > 0

    steps = count(1) if MAX_DFT_STEPS <= 0 else range(1, MAX_DFT_STEPS + 1)
    for step in steps:
        if true_converged(best):
            final = best
            break
        if MAX_DFT_STEPS > 0 and geometry_queries >= MAX_DFT_STEPS:
            break

        if reject_state.consecutive_rejects >= REJECT_FALLBACK_PATIENCE > 0:
            if not apply_dft_fallback(step, "reject"):
                break
            continue

        start, start_label = choose_start(ACTIVE_MODE, initial, current, checkpoint)
        start_fmax = free_fmax(start)
        res = residual_images(true_images, mlp_calc)
        gp_fit = train_cell_aware_gp(
            res,
            include_cell=False,
            index_constraints=free_dof_indices,
            optimize_hyperparameters=False,
            gp_kwargs={
                "regularization": 1e-6,
                "scale_data": False,
                "optimizer": "scipy_lbfgsb",
                "optimizer_max_iter": 15000,
            },
        )
        gp_calc = gp_fit.make_calculator(force_mode="auto")
        candidate, stop_reason, records, path_frames = surrogate_relax(start, mlp_calc, gp_calc, step, maxstep)
        force_acquire = stop_reason.startswith("force_uncertainty ")
        radius = effective_trust_radius(start_fmax, maxstep)
        candidate, move_rmsd, clipped = clip_to_trust_radius(
            start,
            candidate,
            radius,
            free_dof_indices,
            MAX_FREE_ATOM_DISPLACEMENT,
        )
        if clipped:
            write(ROOT / f"candidate_step_{step:04d}_trust_clipped.traj", candidate)

        existing_positions = [img.get_positions() for img in true_images]
        candidate_min_rmsd = min_positions_rmsd(
            candidate.get_positions(), existing_positions, free_dof_indices,
            candidate.cell, candidate.pbc,
        )
        repair_mode, repair_reason = use_path_repair(
            ACTIVE_MODE,
            history,
            candidate,
            true_images,
            free_dof_indices,
        )
        if force_acquire and candidate_min_rmsd < PATH_REPAIR_DUPLICATE_RMSD:
            repair_mode = True
            repair_reason = f"force_acquire_duplicate_rmsd={candidate_min_rmsd:.6g}"
        repair_selection = None
        if repair_mode:
            repair_selection = select_uncertain_path_frame(
                path_frames,
                start_positions=start.get_positions(),
                existing_positions=[img.get_positions() for img in true_images],
                trust_radius=radius,
                duplicate_rmsd=PATH_REPAIR_DUPLICATE_RMSD,
                reference_fmax=start_fmax,
                energy_uncertainty_threshold=UNC_THRESHOLD,
                force_uncertainty_threshold=FORCE_UNC_THRESHOLD,
                dof_indices=free_dof_indices,
                cell=start.cell,
                pbc=start.pbc,
                max_atom_displacement=MAX_FREE_ATOM_DISPLACEMENT,
            )
            if repair_selection is not None:
                candidate = start.copy()
                candidate.set_positions(repair_selection["positions"])
                candidate, move_rmsd, clipped = clip_to_trust_radius(
                    start,
                    candidate,
                    radius,
                    free_dof_indices,
                    MAX_FREE_ATOM_DISPLACEMENT,
                )
                write(ROOT / f"candidate_step_{step:04d}_path_repair.traj", candidate)
                print(
                    f"path repair: {repair_reason}; selected frame "
                    f"{repair_selection['index']} predicted_fmax={repair_selection['predicted_fmax']:.6f} "
                    f"uncF={repair_selection['force_uncertainty']:.6f} "
                    f"rmsd={move_rmsd:.6f} min_prev={repair_selection['min_rmsd_to_existing']:.6f}",
                    flush=True,
                )
            else:
                repair_selection = select_novel_path_frame(
                    path_frames,
                    start_positions=start.get_positions(),
                    existing_positions=existing_positions,
                    trust_radius=radius,
                    duplicate_rmsd=DUPLICATE_RMSD,
                    dof_indices=free_dof_indices,
                    cell=start.cell,
                    pbc=start.pbc,
                    max_atom_displacement=MAX_FREE_ATOM_DISPLACEMENT,
                )
                if repair_selection is not None:
                    candidate = start.copy()
                    candidate.set_positions(repair_selection["positions"])
                    candidate, move_rmsd, clipped = clip_to_trust_radius(
                        start,
                        candidate,
                        radius,
                        free_dof_indices,
                        MAX_FREE_ATOM_DISPLACEMENT,
                    )
                    write(ROOT / f"candidate_step_{step:04d}_novel.traj", candidate)

        candidate_min_rmsd = min_positions_rmsd(
            candidate.get_positions(), existing_positions, free_dof_indices,
            candidate.cell, candidate.pbc,
        )
        if candidate_min_rmsd < DUPLICATE_RMSD:
            novel_selection = select_novel_path_frame(
                path_frames,
                start_positions=start.get_positions(),
                existing_positions=existing_positions,
                trust_radius=radius,
                duplicate_rmsd=DUPLICATE_RMSD,
                dof_indices=free_dof_indices,
                cell=start.cell,
                pbc=start.pbc,
                max_atom_displacement=MAX_FREE_ATOM_DISPLACEMENT,
            )
            if novel_selection is not None:
                candidate = start.copy()
                candidate.set_positions(novel_selection["positions"])
                candidate, move_rmsd, clipped = clip_to_trust_radius(
                    start,
                    candidate,
                    radius,
                    free_dof_indices,
                    MAX_FREE_ATOM_DISPLACEMENT,
                )
                candidate_min_rmsd = min_positions_rmsd(
                    candidate.get_positions(), existing_positions, free_dof_indices,
                    candidate.cell, candidate.pbc,
                )
                repair_selection = novel_selection
                repair_reason = "duplicate_candidate_replaced_with_novel_path_frame"
                write(ROOT / f"candidate_step_{step:04d}_novel.traj", candidate)
                print(
                    f"duplicate candidate replaced by novel frame "
                    f"{novel_selection['index']} min_prev={candidate_min_rmsd:.6f}",
                    flush=True,
                )

        if ENERGY_ACCEPTANCE:
            delta = find_mic(candidate.positions-current.positions, current.cell, current.pbc)[0]
            if np.sum(current.get_forces()*delta) <= 0:
                candidate = current.copy()
                distance = min(maxstep, MAX_FREE_ATOM_DISPLACEMENT)
                candidate.set_positions(current.positions+current.get_forces()*distance/free_fmax(current))
                candidate_min_rmsd = min(atoms_rmsd(candidate, a, free_dof_indices) for a in true_images)
                move_rmsd = atoms_rmsd(current, candidate, free_dof_indices)
                stop_reason = "non_descent_gp_replaced_by_short_true_force_step"

        if candidate_min_rmsd < DUPLICATE_RMSD:
            print(
                f"duplicate candidate: min_rmsd={candidate_min_rmsd:.6g}; "
                "switching to DFT fallback",
                flush=True,
            )
            if not apply_dft_fallback(step, "duplicate", move_rmsd):
                break
            continue

        candidate.wrap()
        evaluated = evaluate_true(candidate, step)
        true_images.append(evaluated)
        dft_calls += int(evaluated.info.get("dft_calls", 1))
        geometry_queries += 1
        vasp_runs += int(evaluated.info.get("vasp_runs", evaluated.info.get("dft_calls", 1)))
        charge_single_points += int(evaluated.info.get("charge_single_points", 0))
        ionic_force_evaluations += int(
            evaluated.info.get("ionic_force_evaluations", evaluated.info.get("dft_calls", 1))
        )
        evaluated_fmax = free_fmax(evaluated)
        improved_current = evaluated_fmax < free_fmax(current) - IMPROVE_TOL
        improved_best = evaluated_fmax < best_fmax - IMPROVE_TOL
        acceptance_details = {}
        if ENERGY_ACCEPTANCE:
            acceptance_details = energy_step_acceptance(current, evaluated)
            accepted = acceptance_details["accepted"]
        elif ACTIVE_MODE in {"reject_trust", "path_repair"}:
            accepted = should_advance_current(improved_current)
        elif ACTIVE_MODE in {"restart_checkpoint", "restart_dft_tail"}:
            accepted = improved_best or evaluated_fmax <= CHECKPOINT_FMAX
        else:
            accepted = improved_best

        if improved_best:
            best = evaluated
            best_fmax = evaluated_fmax
            write(ROOT / "best_true.traj", best)
            if CP_ENABLED:
                write(ROOT / "best_cp.traj", best)

        if evaluated_fmax <= CHECKPOINT_FMAX and (checkpoint_fmax is None or evaluated_fmax < checkpoint_fmax):
            checkpoint = evaluated
            checkpoint_fmax = evaluated_fmax
            write(ROOT / "checkpoint_2xfmax.traj", checkpoint)

        if accepted:
            current = evaluated
            final = current
            maxstep = MAXSTEP
            fallback_tail = None
        else:
            final = best
            maxstep = max(MIN_MAXSTEP, maxstep * REJECT_SHRINK)
        fallback_due = reject_state.record_acceptance(accepted)

        entry = {
            **acceptance_details,
            "current_fmax": free_fmax(current),
            "current_energy": float(current.get_potential_energy()),
            "dft_step": step,
            "true_energy": float(evaluated.get_potential_energy()),
            "true_fmax": evaluated_fmax,
            "reason": stop_reason,
            "start": start_label,
            "accepted": accepted,
            "improved_current": improved_current,
            "improved_best": improved_best,
            "best_fmax": best_fmax,
            "checkpoint_fmax": checkpoint_fmax,
            "candidate_rmsd_from_start": move_rmsd,
            "trust_radius": radius,
            "trust_clipped": clipped,
            "next_maxstep": maxstep,
            "repair_reason": repair_reason,
            "repair_selection": repair_selection,
            "consecutive_rejects": reject_state.consecutive_rejects,
            "fallback_due": fallback_due,
            "dft_calls": dft_calls,
            "geometry_queries": geometry_queries,
            "vasp_runs": vasp_runs,
            "charge_single_points": charge_single_points,
            "ionic_force_evaluations": ionic_force_evaluations,
            "surrogate_records": records,
            **cp_history_fields(evaluated),
        }
        history.append(entry)
        write(ROOT / "current_true.traj", current)
        write(ROOT / "true_path.traj", true_images)
        (ROOT / "history.json").write_text(json.dumps(history, indent=2))
        print(
            f"DFT {step}: E={entry['true_energy']:.8f} fmax={evaluated_fmax:.5f} "
            f"accepted={accepted} best={best_fmax:.5f} start={start_label} reason={stop_reason}",
            flush=True,
        )

    write(ROOT / "optimized.traj", best)
    write(ROOT / "best_true.traj", best)
    if CP_ENABLED:
        write(ROOT / "best_cp.traj", best)
    history[-1]["converged"] = true_converged(best)
    history[-1]["final_best_fmax"] = best_fmax
    history[-1]["dft_calls"] = dft_calls
    history[-1]["geometry_queries"] = geometry_queries
    history[-1]["vasp_runs"] = vasp_runs
    history[-1]["charge_single_points"] = charge_single_points
    history[-1]["ionic_force_evaluations"] = ionic_force_evaluations
    (ROOT / "history.json").write_text(json.dumps(history, indent=2))
    status = "DONE" if history[-1]["converged"] else "NOT_CONVERGED"
    print(status, json.dumps(history[-1]), flush=True)


if __name__ == "__main__":
    main()
