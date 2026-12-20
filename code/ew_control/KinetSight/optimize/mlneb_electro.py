"""Fixed-potential MLNEB helpers in extended ``(R, NELECT)`` space."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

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
    PhysicalConstraintConfig,
    PotentialReference,
    VaspConstantPotentialRecord,
)
from .gp_coordinates import (
    atoms_from_gp_vector as atoms_from_position_vector,
    copy_atoms,
    max_force_norm,
)


RealSinglePoint = Callable[[Any, float], Any]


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

    @property
    def extended_vectors(self) -> np.ndarray:
        """Return packed training vectors ``[R_active, NELECT]``."""

        return electro_path_vectors(self.samples, self.active_dof_indices)

    @property
    def path_vectors(self) -> np.ndarray:
        """Return packed vectors for the current latest path images."""

        return electro_path_vectors(self.path_samples, self.active_dof_indices)


def electro_path_vectors(
    samples: Sequence[ConstantPotentialSample],
    active_dof_indices: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Pack electrochemical samples as GP input vectors."""

    x, _, _ = ConstantPotentialTrainingSet(
        samples,
        active_dof_indices=active_dof_indices,
    ).arrays()
    return x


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
    images: list[Any] = []
    for index, frac in enumerate(np.linspace(0.0, 1.0, n)):
        source = initial if index == 0 else final if index == n - 1 else initial
        image = copy_atoms(source)
        image.set_positions((1.0 - frac) * p0 + frac * p1)
        if hasattr(image, "info"):
            image.info = dict(getattr(image, "info", {}))
            image.info["electro_image_index"] = index
        images.append(image)
    return images


def initial_electron_numbers(initial_nelect: Any, n_images: int) -> list[float]:
    """Accept either one NELECT value or one value per image."""

    if np.isscalar(initial_nelect):
        return [float(initial_nelect)] * int(n_images)
    values = [float(value) for value in initial_nelect]
    if len(values) != int(n_images):
        raise ValueError(
            "initial_nelect sequence length must match n_images, "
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


def choose_image_to_verify(
    predictions: Sequence[tuple[int, ConstantPotentialPrediction]],
    target_voltage: float,
) -> tuple[int, ConstantPotentialPrediction]:
    """Pick the intermediate image that most needs a real DFT check."""

    if not predictions:
        raise ValueError("at least one image prediction is required")

    def score(item: tuple[int, ConstantPotentialPrediction]) -> float:
        _, pred = item
        return float(
            pred.max_force
            + abs(float(pred.voltage) - float(target_voltage))
            + float(pred.uncertainty)
        )

    return max(predictions, key=score)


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
) -> ElectroMLNEBResult:
    """Run a compact fixed-potential MLNEB active-learning loop.

    The path is represented in extended ``(R, NELECT)`` coordinates.  Real
    single-point calls are responsible for returning constant-potential
    energies, forces, voltages, and final electron numbers for each image.
    """

    ref = reference or PotentialReference()
    if bool(delta) and mlp_calculator is None:
        raise ValueError("delta=True requires mlp_calculator")
    if int(max_iterations) < 0:
        raise ValueError("max_iterations must be non-negative")

    n_path_images = int(n_images)
    target_voltage = float(target_voltage)
    optimizer_maxiter = int(optimizer_maxiter)
    max_iterations = int(max_iterations)
    active_learning = active_learning_config or ConstantPotentialActiveLearningConfig()
    constraints = physical_constraints or PhysicalConstraintConfig()
    gp_kwargs = dict(surrogate_kwargs or {})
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
        history.append(
            summarize_sample(
                sample,
                stage="initial_path",
                image_index=image_index,
                iteration=0,
            )
        )

    # Delta learning means GP learns DFT - MLP, while MLP supplies the baseline.
    baseline = (
        ASECalculatorConstantPotentialBaseline(
            mlp_calculator,
            template_atoms=images[0],
        )
        if bool(delta)
        else None
    )
    learner = ConstantPotentialActiveLearner(active_learning)
    converged = False
    last_prediction: Optional[ConstantPotentialPrediction] = None

    # Step 3-5: train GP, optimize every middle image, verify the worst one.
    for iteration in range(1, max_iterations + 1):
        surrogate = ConstantPotentialGPSurrogate.from_samples(
            samples,
            active_dof_indices=active_idx,
            baseline=baseline,
            reference_atoms=images[0],
            **gp_kwargs,
        )
        objective = build_objective(
            target_voltage=target_voltage,
            objective_config=objective_config,
            nelect_bounds=nelect_bounds,
            n_geometry_dof=surrogate.n_geometry_dof,
        )
        optimizer = ConstantPotentialOptimizer(
            surrogate,
            objective,
            physical_constraints=constraints,
        )
        x_rows = electro_path_vectors(current_samples_by_image, active_idx)
        candidates: list[tuple[int, ConstantPotentialPrediction]] = []
        optimized_vectors: dict[int, np.ndarray] = {}
        for image_index in range(1, n_path_images - 1):
            x0 = x_rows[image_index]
            result = optimizer.optimize(x0, maxiter=optimizer_maxiter)
            pred = result.prediction
            pred.voltage_error = float(pred.voltage) - target_voltage
            candidates.append((image_index, pred))
            optimized_vectors[image_index] = result.x
        image_index, pred = choose_image_to_verify(
            candidates,
            target_voltage,
        )
        last_prediction = pred
        x_candidate = optimized_vectors[image_index]
        candidate_atoms = atoms_from_electro_gp_vector(
            images[image_index],
            x_candidate,
            active_dof_indices=active_idx,
        )
        sample = calculation_to_sample(
            real_single_point(copy_atoms(candidate_atoms), float(x_candidate[-1])),
            atoms=candidate_atoms,
            electron_number=float(x_candidate[-1]),
            reference=ref,
            image_index=image_index,
            stage="active_learning",
            target_voltage=target_voltage,
        )
        samples.append(sample)
        current_samples_by_image[image_index] = sample
        images[image_index] = copy_atoms(sample.atoms)
        history.append(
            summarize_sample(
                sample,
                stage="active_learning",
                image_index=image_index,
                iteration=iteration,
                uncertainty=pred.uncertainty,
            )
        )
        converged = learner.update_convergence(
            max_force=sample_max_force(sample),
            voltage_error=float(sample.voltage) - target_voltage,
            uncertainty=float(pred.uncertainty),
        )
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
    )


__all__ = [
    "ElectroMLNEBResult",
    "electro_path_vectors",
    "mlneb_electro",
]
