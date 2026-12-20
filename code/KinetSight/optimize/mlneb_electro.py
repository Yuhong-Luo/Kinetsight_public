"""Fixed-potential MLNEB helpers on the grand-potential surface."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.singlepoint import SinglePointCalculator
from ase.geometry import find_mic
from ase.io import read, write
try:
    from ase.mep import NEB
except ImportError:  # pragma: no cover
    from ase.neb import NEB
from ase.optimize import MDMin

from ..regression import GaussianProcess
from .constant_potential import (
    ASECalculatorConstantPotentialBaseline,
    ConstantPotentialActiveLearner,
    ConstantPotentialActiveLearningConfig,
    ConstantPotentialGPSurrogate,
    ConstantPotentialObjectiveConfig,
    ConstantPotentialOptimizer,
    ConstantPotentialPrediction,
    ConstantPotentialSample,
    ConstantPotentialTrainingSet,
    DampedPotentiostatConfig,
    DampedPotentiostatController,
    LocalChargeQuadraticModel,
    PhysicalConstraintConfig,
    PotentialReference,
    VaspConstantPotentialRecord,
    parse_vasp_constant_potential_outcar,
    propose_nelectron_from_quadratic,
    set_incar_efermi_ref_text,
    set_incar_nelect_text,
    update_incar_tag_text,
)
from .gp_coordinates import (
    atoms_from_gp_vector as atoms_from_position_vector,
    copy_atoms,
    flatten_positions,
    max_force_norm,
)


RealSinglePoint = Callable[[Any, float], Any]


class CPMLNEBVaspSinglePoint:
    """VASPsol++ single points with one persistent restart directory per image."""

    def __init__(
        self,
        *,
        input_dir: str | Path,
        work_root: str | Path,
        vasp_command: str,
        target_voltage: float,
        reference: PotentialReference,
        cache_dir: str | Path | None = None,
        wavecar_threshold: float = 0.15,
        chgcar_threshold: float = 0.8,
    ):
        self.input_dir = Path(input_dir)
        self.work_root = Path(work_root)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else self.work_root / "chgcar_cache"
        self.vasp_command = str(vasp_command)
        self.target_mu = reference.mu_target(target_voltage)
        self.wavecar_threshold = float(wavecar_threshold)
        self.chgcar_threshold = float(chgcar_threshold)
        self.last_positions: dict[int, np.ndarray] = {}
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cached = [int(path.name) for path in self.cache_dir.iterdir() if path.name.isdigit()]
        self.cache_index = max(cached, default=-1) + 1

    def _image_dir(self, image_index: int) -> Path:
        directory = self.work_root / f"{image_index:02d}"
        directory.mkdir(exist_ok=True)
        for name in ("INCAR", "KPOINTS", "POTCAR"):
            source = self.input_dir / name
            target = directory / name
            if source.exists() and not target.exists():
                shutil.copy2(source, target)
        return directory

    @staticmethod
    def _rms_displacement(atoms: Any, reference: Any) -> float:
        positions = (
            reference.get_positions()
            if hasattr(reference, "get_positions")
            else reference
        )
        delta = np.asarray(atoms.get_positions(), dtype=float) - positions
        delta = find_mic(delta, atoms.get_cell(), atoms.pbc)[0]
        return float(np.sqrt(np.mean(np.sum(delta * delta, axis=1))))

    def _nearest_chgcar(self, atoms: Any) -> Optional[Path]:
        best_distance = np.inf
        best = None
        for poscar in self.cache_dir.glob("*/POSCAR"):
            chgcar = poscar.with_name("CHGCAR")
            if not chgcar.exists():
                continue
            distance = self._rms_displacement(atoms, read(poscar))
            if distance < best_distance:
                best_distance, best = distance, chgcar
        return best if best_distance <= self.chgcar_threshold else None

    def _write_incar(self, directory: Path, electron_number: float, mode: str) -> None:
        incar = (directory / "INCAR").read_text(encoding="utf-8", errors="replace")
        incar = set_incar_nelect_text(incar, electron_number)
        incar = set_incar_efermi_ref_text(incar, self.target_mu)
        for tag, value in (
            ("LSOL", ".TRUE."), ("LSOL_SCF", ".TRUE."),
            ("NSW", "0"), ("IBRION", "-1"), ("LWAVE", ".TRUE."),
        ):
            incar = update_incar_tag_text(incar, tag, value)
        if mode == "wavecar":
            controls = (("ISTART", "1"), ("ICHARG", "0"), ("LCHARG", ".FALSE."))
        elif mode == "chgcar":
            controls = (("ISTART", "0"), ("ICHARG", "1"), ("LCHARG", ".TRUE."))
        else:
            controls = (("ISTART", "0"), ("ICHARG", "2"), ("LCHARG", ".TRUE."))
        for tag, value in controls:
            incar = update_incar_tag_text(incar, tag, value)
        (directory / "INCAR").write_text(incar, encoding="utf-8")

    def prepare(self, atoms: Any, electron_number: float) -> tuple[Path, str]:
        """Write the image input and choose its local WAVECAR or global CHGCAR."""

        image_index = int(atoms.info["electro_image_index"])
        directory = self._image_dir(image_index)
        previous = self.last_positions.get(image_index)
        if previous is None and (directory / "WAVECAR").exists() and (directory / "POSCAR").exists():
            previous = read(directory / "POSCAR")
        mode = "fresh"
        if previous is not None and (directory / "WAVECAR").exists():
            if self._rms_displacement(atoms, previous) <= self.wavecar_threshold:
                mode = "wavecar"
        if mode == "fresh":
            chgcar = self._nearest_chgcar(atoms)
            if chgcar is not None:
                shutil.copy2(chgcar, directory / "CHGCAR")
                mode = "chgcar"
        write(directory / "POSCAR", atoms, format="vasp", direct=True, vasp5=True, sort=False)
        self._write_incar(directory, electron_number, mode)
        return directory, mode

    def _save_chgcar(self, atoms: Any, directory: Path) -> None:
        chgcar = directory / "CHGCAR"
        if not chgcar.exists():
            return
        cache = self.cache_dir / f"{self.cache_index:05d}"
        self.cache_index += 1
        cache.mkdir()
        write(cache / "POSCAR", atoms, format="vasp", direct=True, vasp5=True, sort=False)
        shutil.copy2(chgcar, cache / "CHGCAR")

    def __call__(self, atoms: Any, electron_number: float) -> VaspConstantPotentialRecord:
        directory, mode = self.prepare(atoms, electron_number)
        subprocess.run(self.vasp_command, cwd=directory, shell=True, check=True)
        records = parse_vasp_constant_potential_outcar(directory / "OUTCAR")
        record = records[-1]
        with (directory / "cp_history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "energy": record.energy,
                "efermi": record.efermi,
                "efermi_ref": record.efermi_ref,
                "nelect": record.electron_number,
                "voltage_error": record.voltage_error,
                "max_force": record.max_force,
                "positions": atoms.get_positions().tolist(),
                "forces": np.asarray(record.forces).tolist(),
                "restart_mode": mode,
            }) + "\n")
        self.last_positions[int(atoms.info["electro_image_index"])] = np.asarray(
            atoms.get_positions(), dtype=float
        ).copy()
        if mode != "wavecar":
            self._save_chgcar(atoms, directory)
        return record


class GrandPotentialGPSurrogate:
    """Derivative GP for ``Omega(R, mu)`` with ``dOmega/dmu = -(N-N0)``."""

    def __init__(
        self,
        gp: GaussianProcess,
        reference: PotentialReference,
        electron_reference: float,
        n_geometry_dof: int,
        active_dof_indices: Optional[Sequence[int]],
        baseline: Optional[Any] = None,
        reference_atoms: Optional[Any] = None,
    ):
        self.gp = gp
        self._last_electron_prediction = None
        self.reference = reference
        self.electron_reference = float(electron_reference)
        self.n_geometry_dof = int(n_geometry_dof)
        self.baseline = baseline
        self.reference_atoms = None if reference_atoms is None else copy_atoms(reference_atoms)
        self.active_dof_indices = (
            None if active_dof_indices is None
            else np.asarray(active_dof_indices, dtype=int).reshape(-1)
        )

    @classmethod
    def from_samples(
        cls,
        samples: Sequence[ConstantPotentialSample],
        active_dof_indices: Optional[Sequence[int]] = None,
        kernel_list: Optional[list[dict]] = None,
        baseline: Optional[Any] = None,
        **gp_kwargs: Any,
    ) -> "GrandPotentialGPSurrogate":
        unique = unique_electrochemical_samples(samples)
        electron_reference = float(unique[0].electron_number)
        active = (
            None if active_dof_indices is None
            else np.asarray(active_dof_indices, dtype=int).reshape(-1)
        )
        x_rows, energies, gradients = [], [], []
        for sample in unique:
            mu = float(sample.mu_e_observation)
            charge = float(sample.electron_number) - electron_reference
            geometry = flatten_positions(sample.atoms, active)
            force = np.asarray(sample.forces, dtype=float).reshape(-1)
            energy = float(sample.energy)
            if baseline is not None:
                base = baseline.evaluate(sample.atoms, sample.electron_number)
                energy -= float(base.energy)
                force = force - np.asarray(base.forces, dtype=float).reshape(-1)
            if active is not None:
                force = force[active]
            x_rows.append(np.append(geometry, mu))
            energies.append(energy - mu * charge)
            gradients.append(np.append(-force, -charge))
        if kernel_list is None:
            kernel_list = [
                {"type": "gaussian", "width": 1.0, "scaling": 1.0},
                {"type": "noise_multi", "hyperparameters": [1e-3, 1e-2]},
            ]
        gp = GaussianProcess(
            train_fp=np.asarray(x_rows),
            train_target=np.asarray(energies),
            gradients=np.asarray(gradients),
            eval_gradients=True,
            kernel_list=kernel_list,
            scale_data=gp_kwargs.pop("scale_data", True),
            optimize_hyperparameters=gp_kwargs.pop(
                "optimize_hyperparameters", True
            ),
            optimizer=gp_kwargs.pop("optimizer", "scipy_lbfgsb"),
            optimizer_max_iter=gp_kwargs.pop("optimizer_max_iter", 100),
            lengthscale_bounds=gp_kwargs.pop("lengthscale_bounds", (0.05, 50.0)),
            compute_lml=gp_kwargs.pop("compute_lml", False),
            **gp_kwargs,
        )
        return cls(
            gp,
            unique[0].reference,
            electron_reference,
            len(x_rows[0]) - 1,
            active,
            baseline,
            unique[0].atoms,
        )

    def predict_vector(self, x: Sequence[float]) -> ConstantPotentialPrediction:
        x_arr = np.asarray(x, dtype=float).reshape(1, -1)
        out = self.gp.predict(x_arr, uncertainty=True, get_gradients=True)
        grad = np.asarray(out["gradient"], dtype=float).reshape(-1)
        # The fixed surrogate already computed dOmega/dmu along with the forces.
        self._last_electron_prediction = (
            x_arr.copy(), float(self.electron_reference - grad[-1])
        )
        energy = float(np.asarray(out["prediction"]).reshape(-1)[0])
        forces = -grad[: self.n_geometry_dof]
        electron_std = force_std_max = np.inf
        if out.get("gradient_std") is not None:
            std = np.asarray(out["gradient_std"], dtype=float).reshape(-1)
            if std.size == grad.size:
                if np.isfinite(std[-1]) and std[-1] >= 0:
                    electron_std = float(std[-1])
                if np.all(np.isfinite(std[:-1]) & (std[:-1] >= 0)):
                    dofs = self.active_dof_indices
                    if dofs is None:
                        dofs = np.arange(self.n_geometry_dof)
                    elif self.reference_atoms is not None:
                        dofs = np.arange(3 * len(self.reference_atoms))[dofs]
                    # Sum component variances on each atom, including partial masks.
                    variance = np.bincount(dofs // 3, weights=std[:-1] ** 2)
                    force_std_max = float(np.sqrt(variance.max(initial=0.0)))
        if self.baseline is not None:
            atoms = atoms_from_position_vector(
                self.reference_atoms,
                x_arr[0, : self.n_geometry_dof],
                self.active_dof_indices,
            )
            base = self.baseline.evaluate(atoms, self.electron_reference)
            energy += float(base.energy)
            base_forces = np.asarray(base.forces, dtype=float).reshape(-1)
            if self.active_dof_indices is not None:
                base_forces = base_forces[self.active_dof_indices]
            forces += base_forces
        return ConstantPotentialPrediction(
            x=x_arr.reshape(-1).copy(),
            energy=energy,
            forces=forces,
            mu_e=float(x_arr[0, -1]),
            voltage=self.reference.voltage_from_mu(float(x_arr[0, -1])),
            electron_std=electron_std,
            force_std_max=force_std_max,
            uncertainty=float(
                np.asarray(out.get("uncertainty_with_reg", [0.0])).reshape(-1)[0]
            ),
        )

    def predict_electron_number(self, x: Sequence[float]) -> float:
        x_arr = np.asarray(x, dtype=float).reshape(1, -1)
        cached = self._last_electron_prediction
        if cached is not None and np.array_equal(x_arr, cached[0]):
            return cached[1]
        grad = np.asarray(
            self.gp.predict(x_arr, uncertainty=False, get_gradients=True)["gradient"]
        ).reshape(-1)
        return float(self.electron_reference - grad[-1])


def _same_geometry(first, second):
    return np.allclose(first.get_positions(), second.get_positions(), rtol=0.0, atol=1e-8)


def same_electrochemical_point(
    sample: ConstantPotentialSample,
    atoms: Any,
    electron_number: float,
) -> bool:
    return bool(
        abs(float(sample.electron_number) - float(electron_number)) <= 1e-8
        and _same_geometry(sample.atoms, atoms)
    )


def unique_electrochemical_samples(
    samples: Sequence[ConstantPotentialSample],
) -> list[ConstantPotentialSample]:
    unique: list[ConstantPotentialSample] = []
    for sample in samples:
        if not any(
            same_electrochemical_point(
                previous, sample.atoms, sample.electron_number
            )
            for previous in unique
        ):
            unique.append(sample)
    return unique


class _GrandPotentialASECalculator(Calculator):
    """ASE view of ``Omega(R, mu_target)`` at one image."""

    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        surrogate: GrandPotentialGPSurrogate,
        target_mu: float,
        electron_number: float,
        active_dof_indices: Optional[Sequence[int]],
    ):
        super().__init__()
        self.surrogate = surrogate
        self.target_mu = float(target_mu)
        self.electron_number = float(electron_number)
        self.active_dof_indices = active_dof_indices
        self.last_result = None

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        geometry = flatten_positions(self.atoms, self.active_dof_indices)
        x = np.append(geometry, self.target_mu)
        prediction = self.surrogate.predict_vector(x)
        self.electron_number = self.surrogate.predict_electron_number(x)
        result = SimpleNamespace(x=x, prediction=prediction, success=True)
        self.last_result = result
        forces = np.zeros(3 * len(self.atoms))
        if self.active_dof_indices is None:
            forces[:] = result.prediction.forces
        else:
            forces[np.asarray(self.active_dof_indices, dtype=int)] = result.prediction.forces
        self.results["energy"] = float(result.prediction.energy)
        self.results["forces"] = forces.reshape(-1, 3)


@dataclass
class ElectroMLNEBResult:
    """Result object returned by :func:`mlneb_electro`."""

    images: list[Any]
    samples: list[ConstantPotentialSample]
    path_samples: list[ConstantPotentialSample]
    history: list[dict[str, Any]]
    target_voltage: float
    reference: PotentialReference
    converged: bool
    iterations: int
    last_prediction: Optional[ConstantPotentialPrediction] = None
    active_dof_indices: Optional[np.ndarray] = None
    image_diagnostics: Optional[list[dict[str, Any]]] = None

    @property
    def extended_vectors(self) -> np.ndarray:
        """Return packed training vectors ``[R_active, mu]``."""

        return electro_path_vectors(self.samples, self.active_dof_indices)

    @property
    def path_vectors(self) -> np.ndarray:
        """Return packed vectors for the current latest path images."""

        return electro_path_vectors(self.path_samples, self.active_dof_indices)


def electro_path_vectors(
    samples: Sequence[ConstantPotentialSample],
    active_dof_indices: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Pack electrochemical samples as grand-potential GP inputs."""

    return np.asarray([
        np.append(
            flatten_positions(sample.atoms, active_dof_indices),
            sample.mu_e_observation,
        )
        for sample in samples
    ])


def make_linear_path(initial: Any, final: Any, n_images: int) -> list[Any]:
    """Return a simple initial-to-final path including both endpoints."""

    n = int(n_images)
    if n < 2:
        raise ValueError("n_images must include at least initial and final images")
    p0 = np.asarray(initial.get_positions(), dtype=float)
    p1 = np.asarray(final.get_positions(), dtype=float)
    if p0.shape != p1.shape:
        raise ValueError(
            f"initial/final position shapes differ: {p0.shape} and {p1.shape}"
        )
    displacement = p1 - p0
    if hasattr(initial, "get_cell"):
        displacement = find_mic(displacement, initial.get_cell(), initial.pbc)[0]
    images: list[Any] = []
    for index, frac in enumerate(np.linspace(0.0, 1.0, n)):
        source = initial if index == 0 else final if index == n - 1 else initial
        image = copy_atoms(source)
        image.set_positions(p0 + frac * displacement)
        if hasattr(image, "info"):
            image.info = dict(getattr(image, "info", {}))
            image.info["electro_image_index"] = index
        images.append(image)
    return images


def initial_electron_numbers(initial_nelect: Any, n_images: int) -> list[float]:
    """Accept one NELECT, endpoint NELECTs, or one value per image."""

    if np.isscalar(initial_nelect):
        return [float(initial_nelect)] * int(n_images)
    values = [float(value) for value in initial_nelect]
    if len(values) == 2:
        return np.linspace(values[0], values[1], int(n_images)).tolist()
    if len(values) != int(n_images):
        raise ValueError(
            "initial_nelect must contain two endpoint values or match n_images, "
            f"got {len(values)} and {n_images}"
        )
    return values


def image_metadata(
    metadata: Optional[Mapping[str, Any]],
    *,
    image_index: int,
    stage: str,
    target_voltage: float,
) -> dict[str, Any]:
    out = dict(metadata or {})
    out.update(
        {
            "image_index": int(image_index),
            "stage": str(stage),
            "target_voltage": float(target_voltage),
        }
    )
    return out


def calculation_to_sample(
    result: Any,
    *,
    atoms: Any,
    electron_number: float,
    reference: PotentialReference,
    image_index: int,
    stage: str,
    target_voltage: float,
) -> ConstantPotentialSample:
    metadata = image_metadata(
        None,
        image_index=image_index,
        stage=stage,
        target_voltage=target_voltage,
    )
    if isinstance(result, ConstantPotentialSample):
        metadata.update(dict(result.metadata or {}))
        metadata = image_metadata(
            metadata,
            image_index=image_index,
            stage=stage,
            target_voltage=target_voltage,
        )
        return ConstantPotentialSample(
            atoms=result.atoms.copy(),
            electron_number=result.electron_number,
            energy=result.energy,
            forces=result.forces,
            voltage=result.voltage,
            reference=result.reference,
            metadata=metadata,
        )
    if isinstance(result, VaspConstantPotentialRecord):
        sample = result.to_sample(reference=reference, atoms=copy_atoms(atoms))
        if result.efermi_ref != 0.0:
            if result.q_sol is None:
                raise ValueError("CP-MLNEB needs q_sol or OUTCAR ZVAL/ions per type to restore canonical energy")
            # VASPsol TOTEN already includes -q_sol*EFERMI_ref.
            sample.energy += result.efermi_ref * result.q_sol
        metadata.update(dict(sample.metadata or {}))
        return ConstantPotentialSample(
            atoms=sample.atoms,
            electron_number=sample.electron_number,
            energy=sample.energy,
            forces=sample.forces,
            voltage=sample.voltage,
            reference=sample.reference,
            metadata=metadata,
        )
    if isinstance(result, Mapping):
        result_atoms = result.get("atoms", atoms)
        result_metadata = result.get("metadata")
        metadata.update(dict(result_metadata or {}))
        metadata = image_metadata(
            metadata,
            image_index=image_index,
            stage=stage,
            target_voltage=target_voltage,
        )
        return ConstantPotentialSample(
            atoms=copy_atoms(result_atoms),
            electron_number=float(result.get("electron_number", electron_number)),
            energy=float(result["energy"]),
            forces=np.asarray(result["forces"], dtype=float),
            voltage=float(result["voltage"]),
            reference=result.get("reference", reference),
            metadata=metadata,
        )
    raise TypeError(
        "real_single_point must return ConstantPotentialSample, "
        "VaspConstantPotentialRecord, or a mapping with energy/forces/voltage"
    )


def sample_max_force(sample: ConstantPotentialSample) -> float:
    return max_force_norm(sample.forces)


def atoms_from_electro_gp_vector(
    reference_atoms: Any,
    x: Sequence[float],
    active_dof_indices: Optional[Sequence[int]] = None,
) -> Any:
    """Convert ``[R, NELECT]`` into atoms; only the ``R`` block is applied."""

    x_arr = np.asarray(x, dtype=float).reshape(-1)
    return atoms_from_position_vector(
        reference_atoms,
        x_arr[:-1],
        active_dof_indices=active_dof_indices,
    )


def build_objective(
    *,
    target_voltage: float,
    objective_config: Optional[ConstantPotentialObjectiveConfig],
    nelect_bounds: Optional[tuple[float, float]],
    n_geometry_dof: int,
) -> ConstantPotentialObjectiveConfig:
    if objective_config is not None:
        return objective_config
    bounds = None
    if nelect_bounds is not None:
        bounds = [(-np.inf, np.inf)] * int(n_geometry_dof)
        bounds.append((float(nelect_bounds[0]), float(nelect_bounds[1])))
    return ConstantPotentialObjectiveConfig(
        target_voltage=float(target_voltage),
        bounds=bounds,
    )


def summarize_sample(
    sample: ConstantPotentialSample,
    *,
    stage: str,
    image_index: int,
    iteration: int,
    uncertainty: Optional[float] = None,
) -> dict[str, Any]:
    entry = {
        "stage": str(stage),
        "iteration": int(iteration),
        "image_index": int(image_index),
        "electron_number": float(sample.electron_number),
        "energy": float(sample.energy),
        "voltage": float(sample.voltage),
        "target_voltage": float(sample.metadata.get("target_voltage", np.nan))
        if sample.metadata
        else np.nan,
        "max_force": sample_max_force(sample),
    }
    if uncertainty is not None:
        entry["uncertainty"] = float(uncertainty)
    return entry


def _sample_to_charge_record(
    sample: ConstantPotentialSample,
    target_voltage: float,
) -> VaspConstantPotentialRecord:
    return VaspConstantPotentialRecord(
        energy=sample.energy,
        efermi=sample.reference.mu_target(sample.voltage),
        efermi_ref=sample.reference.mu_target(target_voltage),
        electron_number=sample.electron_number,
        positions=np.asarray(sample.atoms.get_positions(), dtype=float),
        forces=sample.forces,
    )


def _new_charge_controller(
    constraints: PhysicalConstraintConfig,
    nelect_bounds: Optional[tuple[float, float]],
    voltage_tol: float,
) -> DampedPotentiostatController:
    return DampedPotentiostatController(DampedPotentiostatConfig(
        initial_damping=1.0,
        initial_max_delta_ne=constraints.max_delta_ne,
        voltage_tolerance=voltage_tol,
        ne_bounds=nelect_bounds,
    ))


def _gp_charge_guess(
    predicted_nelect: float,
    previous_nelect: float,
    max_delta_ne: float,
    nelect_bounds: Optional[tuple[float, float]],
) -> float:
    lower, upper = previous_nelect - max_delta_ne, previous_nelect + max_delta_ne
    if nelect_bounds is not None:
        lower = max(lower, nelect_bounds[0])
        upper = min(upper, nelect_bounds[1])
    if lower > upper:
        raise ValueError("NELECT bounds cannot be reached within max_delta_ne")
    guess = predicted_nelect if np.isfinite(predicted_nelect) else previous_nelect
    return float(np.clip(guess, lower, upper))


def _propose_charge_nelect(
    *,
    sample: ConstantPotentialSample,
    charge_samples: Sequence[ConstantPotentialSample],
    controller: DampedPotentiostatController,
    target_mu: float,
    constraints: PhysicalConstraintConfig,
    nelect_bounds: Optional[tuple[float, float]],
    quadratic_rmse_tolerance: float,
) -> tuple[float, str]:
    current = float(sample.electron_number)
    observed = np.array([item.electron_number for item in charge_samples])
    step = controller.propose_next_nelect()
    fallback = _gp_charge_guess(step.next_nelect, current, controller.max_delta_ne, nelect_bounds)
    fresh_fallback = not np.any(np.abs(observed - fallback) <= 1e-8)
    if step.reason == "bracketed secant voltage update" and fresh_fallback:
        return fallback, "bracketed_secant"

    if len(observed) >= 2 and np.ptp(observed) >= constraints.min_ne_span_for_capacitance:
        mu = np.array([item.mu_e_observation for item in charge_samples])
        model = LocalChargeQuadraticModel.fit(
            observed,
            [item.energy for item in charge_samples],
            reference_ne=current,
            chemical_potentials=mu,
        )
        fitted_mu = model.linear + model.curvature * (observed - current)
        if (model.is_convex and model.rmse <= quadratic_rmse_tolerance
                and np.max(np.abs(fitted_mu - mu)) <= constraints.voltage_tolerance):
            candidate = propose_nelectron_from_quadratic(
                model, target_mu, current, max_delta_ne=None,
            )
            candidate = _gp_charge_guess(candidate, current, controller.max_delta_ne, nelect_bounds)
            if not np.any(np.abs(observed - candidate) <= 1e-8):
                return candidate, "quadratic"
    if fresh_fallback:
        return fallback, "damped"
    raise RuntimeError(
        f"Charge search stalled at NELECT={current:g}, U={sample.voltage:g} V "
        f"(voltage error {step.voltage_error:+g} V); proposed NELECT={fallback:g} was already sampled"
    )


def choose_image_to_verify(
    candidates: Sequence[Mapping[str, Any]],
    learner: ConstantPotentialActiveLearner,
) -> tuple[int, ConstantPotentialPrediction]:
    """Pick the intermediate image that most needs a real DFT check."""

    if not candidates:
        raise ValueError("at least one image prediction is required")
    failed = [candidate for candidate in candidates if not candidate["success"]]
    if failed:
        chosen = max(
            failed,
            key=lambda candidate: abs(float(candidate["voltage_error"]))
            + float(candidate["uncertainty"]),
        )
    else:
        ranked = learner.rank(candidates)
        chosen = max(
            ranked,
            key=lambda candidate: (
                bool(candidate["climbing"]),
                float(candidate["neb_force"]),
                float(candidate["score"]),
            ),
        )
    return int(chosen["image_index"]), chosen["prediction"]


class _MeasuredNEB(NEB):
    """Restrict spring and climbing-image forces to the same active coordinates as DFT."""

    def __init__(self, images, active_idx, **kwargs):
        super().__init__(images, **kwargs)
        self.active_idx = active_idx

    def get_forces(self):
        forces = super().get_forces()
        if self.active_idx is None:
            return forces
        flat = forces.reshape(self.nimages - 2, -1)
        masked = np.zeros_like(flat)
        masked[:, self.active_idx] = flat[:, self.active_idx]
        return masked.reshape(forces.shape)


def _project_band(neb, samples, target_mu, active_idx, estimates, gp_n0):
    """Project a band using current SPs or trusted GP values in one energy gauge."""
    n0 = samples[0].electron_number
    diagnostics = []
    for index, (image, sample) in enumerate(zip(neb.images, samples)):
        if index in estimates:
            pred, nelect = estimates[index]
            omega = pred.energy + target_mu * (n0 - gp_n0)
            values = np.asarray(pred.forces).ravel()
            voltage = error = None
            source = "gp"
        else:
            nelect = sample.electron_number
            omega = sample.energy - target_mu * (nelect - n0)
            values = np.asarray(sample.forces).ravel()
            if active_idx is not None:
                values = values[active_idx]
            voltage, error = sample.voltage, target_mu - sample.mu_e_observation
            source = "sp"
        forces = np.zeros((len(image), 3))
        forces.ravel()[slice(None) if active_idx is None else active_idx] = values
        image.calc = SinglePointCalculator(image, energy=omega, forces=forces)
        diagnostics.append(dict(image_index=index, grand_potential=omega,
                                source=source, electron_number=nelect, voltage=voltage,
                                voltage_error=error,
                                neb_force=0.0, climbing=False, success=True))
    projected = neb.get_forces().reshape(len(samples) - 2, len(neb.images[0]), 3)
    if not np.isfinite(projected).all():
        raise ValueError("Non-finite CI-NEB force")
    for index, force in enumerate(projected, 1):
        diagnostics[index]["neb_force"] = max_force_norm(force)
    diagnostics[neb.imax]["climbing"] = True
    return diagnostics


def _measure_band(neb, samples, target_mu, active_idx):
    return _project_band(neb, samples, target_mu, active_idx, {}, samples[0].electron_number)


def mlneb_electro(
    *,
    initial: Any,
    final: Any,
    real_single_point: RealSinglePoint,
    initial_nelect: Any,
    target_voltage: float,
    reference: Optional[PotentialReference] = None,
    n_images: int = 7,
    max_iterations: int = 20,
    mlp_calculator: Optional[Any] = None,
    delta: bool = False,
    nelect_bounds: Optional[tuple[float, float]] = None,
    active_dof_indices: Optional[Sequence[int]] = None,
    optimizer_maxiter: int = 200,
    active_learning_config: Optional[ConstantPotentialActiveLearningConfig] = None,
    objective_config: Optional[ConstantPotentialObjectiveConfig] = None,
    physical_constraints: Optional[PhysicalConstraintConfig] = None,
    surrogate_kwargs: Optional[Mapping[str, Any]] = None,
    k: float = 0.1,
    fmax: float = 0.05,
    ml_steps: int = 10,
    dt: float = 0.025,
    neb_method: str = "improvedtangent",
    quadratic_rmse_tolerance: float = 0.02,
    restart_samples: Optional[Sequence[ConstantPotentialSample]] = None,
    prior_samples: Optional[Sequence[ConstantPotentialSample]] = None,
    sampling_mode: str = "uncertainty",
    electron_uncertainty_tolerance: float = 0.05,
    force_uncertainty_tolerance: Optional[float] = None,
) -> ElectroMLNEBResult:
    """Run a compact fixed-potential MLNEB active-learning loop.

    In uncertainty mode, trust a new geometry if both its electron-number
    standard deviation (electrons) and force standard deviation (eV/Å) pass.
    Current SPs take precedence. Full-band mode measures every moved image.
    Both modes validate the final band with measured potential and CI forces.
    ``prior_samples`` retains earlier training points, excluding current restart seeds.
    """

    ref = reference or PotentialReference()
    if bool(delta) and mlp_calculator is None:
        raise ValueError("delta=True requires mlp_calculator")
    if int(max_iterations) < 0:
        raise ValueError("max_iterations must be non-negative")

    n_path_images = int(n_images)
    if max_iterations > 0 and n_path_images < 3:
        raise ValueError("CI-NEB requires at least one intermediate image")
    target_voltage = float(target_voltage)
    target_mu = ref.mu_target(target_voltage)
    max_iterations = int(max_iterations)
    active_learning = active_learning_config or ConstantPotentialActiveLearningConfig()
    constraints = physical_constraints or PhysicalConstraintConfig()
    voltage_tol = min(constraints.voltage_tolerance, active_learning.voltage_tolerance)
    force_tol = min(float(fmax), active_learning.force_tolerance)
    if sampling_mode not in ("uncertainty", "full_band"):
        raise ValueError("sampling_mode must be 'uncertainty' or 'full_band'")
    force_std_tol = force_tol if force_uncertainty_tolerance is None else force_uncertainty_tolerance
    if not all(np.isfinite(v) and v >= 0 for v in (force_std_tol, electron_uncertainty_tolerance)):
        raise ValueError("uncertainty tolerances must be finite and nonnegative")
    if nelect_bounds is None:
        nelect_bounds = constraints.ne_bounds
    gp_kwargs = dict(surrogate_kwargs or {})
    if delta:
        gp_kwargs["baseline"] = ASECalculatorConstantPotentialBaseline(
            mlp_calculator, initial
        )
    active_idx = (
        None
        if active_dof_indices is None
        else np.asarray(active_dof_indices, dtype=int).reshape(-1)
    )

    # Step 1: build the starting electrochemical path.
    images = make_linear_path(initial, final, n_path_images)
    if restart_samples is not None:
        if len(restart_samples) != n_path_images:
            raise ValueError("restart_samples must contain one real sample per image")
        images = [copy_atoms(sample.atoms) for sample in restart_samples]
        for index, image in enumerate(images):
            image.info["electro_image_index"] = index
    nelects = initial_electron_numbers(initial_nelect, n_path_images)
    samples: list[ConstantPotentialSample] = list(prior_samples or ())
    current_samples_by_image: list[ConstantPotentialSample] = []
    history: list[dict[str, Any]] = []

    # Step 2: run or read one real calculation per image to seed the GP.
    for image_index, (image, nelect) in enumerate(zip(images, nelects)):
        sample = calculation_to_sample(
            (real_single_point(copy_atoms(image), float(nelect))
             if restart_samples is None else restart_samples[image_index]),
            atoms=image,
            electron_number=float(nelect),
            reference=ref,
            image_index=image_index,
            stage="initial_path",
            target_voltage=target_voltage,
        )
        samples.append(sample)
        current_samples_by_image.append(sample)
        images[image_index] = copy_atoms(sample.atoms)
        nelects[image_index] = sample.electron_number
        history.append(
            summarize_sample(
                sample,
                stage="initial_path",
                image_index=image_index,
                iteration=0,
            )
        )

    charge_samples = [[sample] for sample in current_samples_by_image]
    controllers = [_new_charge_controller(constraints, nelect_bounds, voltage_tol) for _ in images]
    for controller, sample in zip(controllers, current_samples_by_image):
        controller.update(_sample_to_charge_record(sample, target_voltage))

    def record_sp(index, nelect, phase, model, prediction=None):
        image = images[index]
        sample = calculation_to_sample(
            real_single_point(copy_atoms(image), nelect), atoms=image,
            electron_number=nelect, reference=ref, image_index=index,
            stage="active_learning", target_voltage=target_voltage,
        )
        if not _same_geometry(sample.atoms, image):
            raise ValueError(f"Single point returned a different geometry for image {index}")
        current_samples_by_image[index] = sample
        samples.append(sample)
        charge_samples[index].append(sample)
        controllers[index].update(_sample_to_charge_record(sample, target_voltage))
        entry = summarize_sample(
            sample, stage="active_learning", image_index=index, iteration=iteration,
            uncertainty=prediction.uncertainty if prediction is not None else None,
        )
        entry.update(phase=phase, charge_model=model)
        history.append(entry)
        return entry

    def off_target():
        missing = []
        for i, sample in enumerate(current_samples_by_image):
            if not np.isfinite(sample.voltage) or not np.isfinite(sample.energy):
                raise ValueError(f"Non-finite measured energy or voltage for image {i}")
            if _same_geometry(images[i], sample.atoms) and abs(sample.voltage - target_voltage) > voltage_tol:
                missing.append(i)
        return missing

    surrogate = None
    trained_size = -1
    last_prediction = None

    def acquire(phase, *, force_all):
        """Sample uncovered geometries, then recheck trusted images after a refit."""
        nonlocal surrogate, trained_size, last_prediction
        while True:
            unknown = [i for i, s in enumerate(current_samples_by_image)
                       if not _same_geometry(images[i], s.atoms)]
            if not unknown:
                return {}
            if trained_size != len(samples):
                surrogate = None
                gc.collect()
                surrogate = GrandPotentialGPSurrogate.from_samples(
                    samples, active_dof_indices=active_idx, **gp_kwargs,
                )
                trained_size = len(samples)
            trusted = {}
            for i in unknown:
                previous = current_samples_by_image[i].electron_number
                x = np.append(flatten_positions(images[i], active_idx), target_mu)
                pred = surrogate.predict_vector(x)
                last_prediction = pred
                n = surrogate.predict_electron_number(x)
                e_limit = electron_uncertainty_tolerance
                if not force_all:
                    cap, fallback = controllers[i]._capacitance()
                    if not fallback:
                        e_limit = min(e_limit, voltage_tol * cap)
                    feasible = nelect_bounds is None or nelect_bounds[0] <= n <= nelect_bounds[1]
                    if (np.isfinite(n) and feasible and 0 <= pred.electron_std <= e_limit
                            and 0 <= pred.force_std_max <= force_std_tol
                            and np.isfinite(pred.energy) and np.isfinite(pred.forces).all()):
                        trusted[i] = (pred, n)
                        continue
                guess = _gp_charge_guess(n, previous, constraints.max_delta_ne, nelect_bounds)
                charge_samples[i] = []
                controllers[i] = _new_charge_controller(constraints, nelect_bounds, voltage_tol)
                model = "grand_gp" if np.isfinite(n) else "previous_real_nelect"
                entry = record_sp(i, guess, phase, model, pred)
                entry.update(previous_nelect=previous, gp_nelect=n if np.isfinite(n) else None,
                             proposed_nelect=guess, electron_std=pred.electron_std, electron_std_limit=e_limit,
                             force_std_max=pred.force_std_max)
            if len(trusted) == len(unknown) or not trusted:
                return trusted

    converged = False
    consecutive = 0
    iteration = 0
    image_diagnostics = []
    neb = dynamics = None
    for iteration in range(1, max_iterations + 1):
        if consecutive:
            # Each confirmation is an independent set of real SPs.
            for i, sample in enumerate(current_samples_by_image):
                record_sp(i, sample.electron_number, "confirmation", "fixed_nelect")
        else:
            for i in off_target():
                candidate, model = _propose_charge_nelect(
                    sample=current_samples_by_image[i], charge_samples=charge_samples[i],
                    controller=controllers[i], target_mu=target_mu, constraints=constraints,
                    nelect_bounds=nelect_bounds,
                    quadratic_rmse_tolerance=quadratic_rmse_tolerance,
                )
                record_sp(i, candidate, "charge", model)
        if off_target():
            consecutive = 0
            image_diagnostics = []
            continue

        if neb is None:
            neb = _MeasuredNEB(images, active_idx, k=k, method=neb_method, climb=True)
        estimates = acquire("uncertainty", force_all=sampling_mode == "full_band")
        if off_target():
            image_diagnostics = []
            continue
        image_diagnostics = _project_band(
            neb, current_samples_by_image, target_mu, active_idx, estimates, samples[0].electron_number,
        )
        if estimates and max(d["neb_force"] for d in image_diagnostics) <= force_tol:
            acquire("validation", force_all=True)
            if off_target():
                image_diagnostics = []
                continue
            image_diagnostics = _measure_band(neb, current_samples_by_image, target_mu, active_idx)
        if max(d["neb_force"] for d in image_diagnostics) <= force_tol:
            consecutive += 1
            if consecutive >= active_learning.required_consecutive:
                converged = True
                break
            continue
        consecutive = 0
        if ml_steps <= 0:
            break

        if dynamics is None:
            dynamics = MDMin(neb, dt=dt, maxstep=constraints.max_geometry_step, logfile=None)
        before = [image.get_positions() for image in images]
        dynamics.step()
        moved = []
        for i in range(1, n_path_images - 1):
            if np.allclose(images[i].get_positions(), before[i], atol=1e-8, rtol=0):
                images[i].set_positions(before[i])
            else:
                moved.append(i)
        if not moved:
            break

        image_diagnostics = []
        if sampling_mode == "full_band":
            acquire("neb", force_all=True)

    if iteration and not converged:
        acquire("validation", force_all=True)
        if not off_target() and neb is not None:
            image_diagnostics = _measure_band(neb, current_samples_by_image, target_mu, active_idx)
            converged = (active_learning.required_consecutive <= 1 and
                         max(d["neb_force"] for d in image_diagnostics) <= force_tol)

    return ElectroMLNEBResult(
        images=images,
        samples=samples,
        path_samples=list(current_samples_by_image),
        history=history,
        target_voltage=target_voltage,
        reference=ref,
        converged=converged,
        iterations=iteration,
        last_prediction=last_prediction,
        active_dof_indices=active_idx,
        image_diagnostics=image_diagnostics,
    )


__all__ = [
    "ElectroMLNEBResult",
    "electro_path_vectors",
    "mlneb_electro",
]
