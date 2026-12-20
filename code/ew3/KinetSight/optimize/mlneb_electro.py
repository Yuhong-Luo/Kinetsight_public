"""Fixed-potential MLNEB helpers on the grand-potential surface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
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
    PhysicalConstraintConfig,
    PotentialReference,
    VaspConstantPotentialRecord,
    diagnose_charge_branch,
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
                force -= np.asarray(base.forces, dtype=float).reshape(-1)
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
        energy = float(np.asarray(out["prediction"]).reshape(-1)[0])
        forces = -grad[: self.n_geometry_dof]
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
            uncertainty=float(
                np.asarray(out.get("uncertainty_with_reg", [0.0])).reshape(-1)[0]
            ),
        )

    def predict_electron_number(self, x: Sequence[float]) -> float:
        x_arr = np.asarray(x, dtype=float).reshape(1, -1)
        grad = np.asarray(
            self.gp.predict(x_arr, uncertainty=False, get_gradients=True)["gradient"]
        ).reshape(-1)
        return float(self.electron_reference - grad[-1])


def same_electrochemical_point(
    sample: ConstantPotentialSample,
    atoms: Any,
    electron_number: float,
) -> bool:
    return bool(
        abs(float(sample.electron_number) - float(electron_number)) <= 1e-8
        and np.allclose(
            sample.atoms.get_positions(), atoms.get_positions(), rtol=0.0, atol=1e-8
        )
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
) -> DampedPotentiostatController:
    return DampedPotentiostatController(DampedPotentiostatConfig(
        initial_damping=1.0,
        initial_max_delta_ne=constraints.max_delta_ne,
        voltage_tolerance=constraints.voltage_tolerance,
        ne_bounds=nelect_bounds,
    ))


def _propose_charge_nelect(
    *,
    image: Any,
    sample: ConstantPotentialSample,
    charge_samples: Sequence[ConstantPotentialSample],
    controller: DampedPotentiostatController,
    surrogate: GrandPotentialGPSurrogate,
    target_mu: float,
    constraints: PhysicalConstraintConfig,
    active_dof_indices: Optional[Sequence[int]],
    nelect_bounds: Optional[tuple[float, float]],
    quadratic_rmse_tolerance: float,
) -> tuple[float, str, ConstantPotentialPrediction]:
    current = float(sample.electron_number)
    candidate = float(controller.propose_next_nelect().next_nelect)
    source = "damped"

    if len(charge_samples) >= 3:
        model, diagnostic = diagnose_charge_branch(
            [item.electron_number for item in charge_samples],
            [item.energy for item in charge_samples],
            reference_ne=current,
            max_quadratic_rmse=quadratic_rmse_tolerance,
        )
        if diagnostic.smooth_branch:
            candidate = propose_nelectron_from_quadratic(
                model,
                target_mu=target_mu,
                current_nelect=current,
                max_delta_ne=constraints.max_delta_ne,
                bounds=nelect_bounds,
            )
            source = "quadratic"

    geometry = flatten_positions(image, active_dof_indices)
    prediction = surrogate.predict_vector(np.append(geometry, target_mu))
    return candidate, source, prediction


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
) -> ElectroMLNEBResult:
    """Run a compact fixed-potential MLNEB active-learning loop.

    The surrogate learns ``Omega(R, mu)``.  Every fixed-charge VASP point is
    placed at its measured ``mu`` and contributes energy, force, and charge
    derivative observations.
    """

    ref = reference or PotentialReference()
    if bool(delta) and mlp_calculator is None:
        raise ValueError("delta=True requires mlp_calculator")
    if int(max_iterations) < 0:
        raise ValueError("max_iterations must be non-negative")

    n_path_images = int(n_images)
    target_voltage = float(target_voltage)
    target_mu = ref.mu_target(target_voltage)
    max_iterations = int(max_iterations)
    active_learning = active_learning_config or ConstantPotentialActiveLearningConfig()
    constraints = physical_constraints or PhysicalConstraintConfig()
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
    nelects = initial_electron_numbers(initial_nelect, n_path_images)
    samples: list[ConstantPotentialSample] = []
    current_samples_by_image: list[ConstantPotentialSample] = []
    history: list[dict[str, Any]] = []

    # Step 2: run or read one real calculation per image to seed the GP.
    for image_index, (image, nelect) in enumerate(zip(images, nelects)):
        sample = calculation_to_sample(
            real_single_point(copy_atoms(image), float(nelect)),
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

    learner = ConstantPotentialActiveLearner(active_learning)
    converged = False
    last_prediction: Optional[ConstantPotentialPrediction] = None
    image_diagnostics: list[dict[str, Any]] = []
    charge_samples_by_image = [[sample] for sample in current_samples_by_image]
    charge_valid = [True] * n_path_images
    charge_controllers = [
        _new_charge_controller(constraints, nelect_bounds)
        for _ in range(n_path_images)
    ]
    for controller, sample in zip(charge_controllers, current_samples_by_image):
        controller.update(_sample_to_charge_record(sample, target_voltage))

    # Train on every unique real point after the Legendre transform to (R, mu).
    for iteration in range(1, max_iterations + 1):
        surrogate = GrandPotentialGPSurrogate.from_samples(
            samples,
            active_dof_indices=active_idx,
            **gp_kwargs,
        )

        unready = [
            index for index, sample in enumerate(current_samples_by_image)
            if not charge_valid[index]
            or abs(float(sample.voltage) - target_voltage)
            > constraints.voltage_tolerance
        ]
        if unready:
            image_index = max(
                unready,
                key=lambda index: (
                    not charge_valid[index],
                    abs(float(current_samples_by_image[index].voltage) - target_voltage),
                ),
            )
            previous = current_samples_by_image[image_index]
            if charge_valid[image_index]:
                proposed_nelect, charge_model, pred = _propose_charge_nelect(
                    image=images[image_index],
                    sample=previous,
                    charge_samples=charge_samples_by_image[image_index],
                    controller=charge_controllers[image_index],
                    surrogate=surrogate,
                    target_mu=target_mu,
                    constraints=constraints,
                    active_dof_indices=active_idx,
                    nelect_bounds=nelect_bounds,
                    quadratic_rmse_tolerance=quadratic_rmse_tolerance,
                )
            else:
                vector = np.append(
                    flatten_positions(images[image_index], active_idx), target_mu
                )
                proposed_nelect = float(np.clip(
                    surrogate.predict_electron_number(vector),
                    previous.electron_number - constraints.max_delta_ne,
                    previous.electron_number + constraints.max_delta_ne,
                ))
                if nelect_bounds is not None:
                    proposed_nelect = float(np.clip(proposed_nelect, *nelect_bounds))
                charge_model = "grand_gp"
                pred = surrogate.predict_vector(vector)
                charge_samples_by_image[image_index] = []
                charge_controllers[image_index] = _new_charge_controller(
                    constraints, nelect_bounds
                )
            last_prediction = pred
            sample = calculation_to_sample(
                real_single_point(copy_atoms(images[image_index]), proposed_nelect),
                atoms=images[image_index],
                electron_number=proposed_nelect,
                reference=ref,
                image_index=image_index,
                stage="active_learning",
                target_voltage=target_voltage,
            )
            samples.append(sample)
            charge_samples_by_image[image_index].append(sample)
            charge_controllers[image_index].update(
                _sample_to_charge_record(sample, target_voltage)
            )
            current_samples_by_image[image_index] = sample
            images[image_index] = copy_atoms(sample.atoms)
            nelects[image_index] = sample.electron_number
            charge_valid[image_index] = True
            entry = summarize_sample(
                sample,
                stage="active_learning",
                image_index=image_index,
                iteration=iteration,
                uncertainty=pred.uncertainty,
            )
            entry.update({"phase": "charge", "charge_model": charge_model})
            history.append(entry)
            continue

        calculators = []
        for image, nelect in zip(images, nelects):
            calculator = _GrandPotentialASECalculator(
                surrogate,
                target_mu,
                nelect,
                active_idx,
            )
            image.calc = calculator
            calculators.append(calculator)
        neb = NEB(images, k=k, method=neb_method, climb=True)
        for image in images:
            image.get_forces()
        neb_forces = neb.get_forces()
        neb_force_by_image = {index: 0.0 for index in range(n_path_images)}
        n_atoms = len(images[0])
        for index in range(1, n_path_images - 1):
            neb_force_by_image[index] = max_force_norm(
                neb_forces[(index - 1) * n_atoms:index * n_atoms]
            )
        climbing_image = int(neb.imax)
        max_uncertainty = max(
            calc.last_result.prediction.uncertainty for calc in calculators
        )
        band_converged = (
            max(neb_force_by_image.values()) <= float(fmax)
            and max_uncertainty <= float(active_learning.uncertainty_tolerance)
        )
        old_positions = [image.get_positions().copy() for image in images]
        if (
            not band_converged
            and int(ml_steps) > 0
        ):
            MDMin(neb, dt=dt, logfile=None).run(fmax=fmax, steps=1)
            for image in images:
                image.get_forces()
            neb_forces = neb.get_forces()
            for index in range(1, n_path_images - 1):
                neb_force_by_image[index] = max_force_norm(
                    neb_forces[(index - 1) * n_atoms:index * n_atoms]
                )
                if not np.allclose(images[index].get_positions(), old_positions[index]):
                    charge_valid[index] = False
                    nelects[index] = calculators[index].electron_number
            climbing_image = int(neb.imax)

        training_vectors = electro_path_vectors(samples, active_idx)
        candidates = []
        image_diagnostics = []
        for index, (image, calculator) in enumerate(zip(images, calculators)):
            result = calculator.last_result
            pred = result.prediction
            vector = np.append(
                flatten_positions(image, active_idx), target_mu
            )
            distance = float(np.min(np.linalg.norm(training_vectors - vector, axis=1)))
            image_diagnostics.append({
                "image_index": index,
                "electron_number": calculator.electron_number,
                "grand_potential": pred.energy,
                "voltage": current_samples_by_image[index].voltage,
                "voltage_error": current_samples_by_image[index].voltage - target_voltage,
                "uncertainty": pred.uncertainty,
                "neb_force": neb_force_by_image[index],
                "climbing": index == climbing_image,
                "success": result.success,
            })
            duplicate = any(
                same_electrochemical_point(sample, image, calculator.electron_number)
                for sample in samples
            )
            if 0 < index < n_path_images - 1 and not duplicate:
                candidates.append({
                    "image_index": index,
                    "prediction": pred,
                    "voltage_error": current_samples_by_image[index].voltage - target_voltage,
                    "uncertainty": pred.uncertainty,
                    "distance": distance,
                    "neb_force": neb_force_by_image[index],
                    "climbing": index == climbing_image,
                    "success": result.success,
                })
        if not candidates:
            validated = learner.update_convergence(
                max_force=max(neb_force_by_image.values()),
                voltage_error=max(
                    abs(sample.voltage - target_voltage)
                    for sample in current_samples_by_image
                ),
                uncertainty=max_uncertainty,
            )
            converged = band_converged and validated
            if converged:
                break
            continue
        image_index, pred = choose_image_to_verify(candidates, learner)
        last_prediction = pred
        candidate_atoms = images[image_index]
        previous_nelect = current_samples_by_image[image_index].electron_number
        candidate_nelect = float(np.clip(
            calculators[image_index].electron_number,
            previous_nelect - constraints.max_delta_ne,
            previous_nelect + constraints.max_delta_ne,
        ))
        if nelect_bounds is not None:
            candidate_nelect = float(np.clip(candidate_nelect, *nelect_bounds))
        sample = calculation_to_sample(
            real_single_point(copy_atoms(candidate_atoms), candidate_nelect),
            atoms=candidate_atoms,
            electron_number=candidate_nelect,
            reference=ref,
            image_index=image_index,
            stage="active_learning",
            target_voltage=target_voltage,
        )
        samples.append(sample)
        if not charge_valid[image_index]:
            charge_samples_by_image[image_index] = []
            charge_controllers[image_index] = _new_charge_controller(
                constraints, nelect_bounds
            )
        charge_samples_by_image[image_index].append(sample)
        charge_controllers[image_index].update(
            _sample_to_charge_record(sample, target_voltage)
        )
        charge_valid[image_index] = True
        current_samples_by_image[image_index] = sample
        images[image_index] = copy_atoms(sample.atoms)
        nelects[image_index] = sample.electron_number
        entry = summarize_sample(
            sample,
            stage="active_learning",
            image_index=image_index,
            iteration=iteration,
            uncertainty=pred.uncertainty,
        )
        entry.update({
            "phase": "neb",
            "charge_model": "fixed_nelect",
            "neb_force": neb_force_by_image[image_index],
            "climbing": image_index == climbing_image,
            "distance": next(
                candidate["distance"]
                for candidate in candidates
                if candidate["image_index"] == image_index
            ),
        })
        history.append(entry)
        validated = learner.update_convergence(
            max_force=(sample_max_force(sample) if band_converged else np.inf),
            voltage_error=float(sample.voltage) - target_voltage,
            uncertainty=float(pred.uncertainty),
        )
        converged = band_converged and validated
        if converged:
            return ElectroMLNEBResult(
                images=images,
                samples=samples,
                path_samples=list(current_samples_by_image),
                history=history,
                target_voltage=target_voltage,
                reference=ref,
                converged=True,
                iterations=iteration,
                last_prediction=last_prediction,
                active_dof_indices=active_idx,
                image_diagnostics=image_diagnostics,
            )

    return ElectroMLNEBResult(
        images=images,
        samples=samples,
        path_samples=list(current_samples_by_image),
        history=history,
        target_voltage=target_voltage,
        reference=ref,
        converged=converged,
        iterations=max_iterations,
        last_prediction=last_prediction,
        active_dof_indices=active_idx,
        image_diagnostics=image_diagnostics,
    )


__all__ = [
    "ElectroMLNEBResult",
    "electro_path_vectors",
    "mlneb_electro",
]
