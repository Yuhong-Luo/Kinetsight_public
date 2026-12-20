"""Cell-aware GP utilities for TSASE solid-state NEB workflows.

This module is intentionally separate from :mod:`optimize.mlneb`.  The normal
ASE-NEB MLNEB path remains position-only; SSNEB can use these helpers to train
and evaluate a GP on generalized coordinates containing both atom positions and
cell degrees of freedom.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.stress import (
    full_3x3_to_voigt_6_stress,
    voigt_6_to_full_3x3_stress,
)

from .gp_coordinates import flatten_positions, forces_to_energy_gradient

try:
    from ..regression import GaussianProcess
except ImportError:  # pragma: no cover - direct file import in lightweight tests
    from regression import GaussianProcess  # type: ignore


def _as_full_stress(stress: np.ndarray) -> np.ndarray:
    """Return a symmetric 3x3 stress tensor from ASE Voigt or full format."""
    stress = np.asarray(stress, dtype=float)
    if stress.shape == (6,):
        return voigt_6_to_full_3x3_stress(stress)
    return stress.reshape(3, 3)


def _tsase_lower_stress_to_voigt(stress: np.ndarray) -> np.ndarray:
    """Return ASE Voigt stress using TSASE's lower-triangular shear slots.

    ASE's generic full-matrix converter averages upper/lower shear entries.
    TSASE SSNEB does not: it maps Voigt ``[yz, xz, xy]`` directly into
    ``cell_force[2,1]``, ``cell_force[2,0]`` and ``cell_force[1,0]``.  The GP
    cell force is lower-triangular, so preserve those entries exactly.
    """
    stress = np.asarray(stress, dtype=float).reshape(3, 3)
    return np.array(
        [
            stress[0, 0],
            stress[1, 1],
            stress[2, 2],
            stress[2, 1],
            stress[2, 0],
            stress[1, 0],
        ],
        dtype=float,
    )


def atoms_to_gp_vector(
    atoms,
    *,
    include_cell: bool = False,
    cell_scale: float = 1.0,
) -> np.ndarray:
    """Flatten atom positions and, optionally, the simulation cell.

    The cell block is stored as ``cell_scale * cell.reshape(-1)``.  The scale is
    deliberately explicit because atom coordinates and lattice components have
    different numerical ranges in SSNEB.
    """
    pos = flatten_positions(atoms)
    if not include_cell:
        return pos.copy()
    cell = np.asarray(atoms.cell.array, dtype=float).reshape(-1)
    return np.concatenate([pos, float(cell_scale) * cell])


def cell_force_from_stress(
    atoms,
    *,
    stress: Optional[np.ndarray] = None,
    external_stress: Optional[np.ndarray] = None,
    fixstrain: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Convert ASE stress into a 3x3 generalized cell force.

    ASE stress follows the usual convention where the virial is
    ``-V * stress``.  TSASE SSNEB needs a generalized force on the cell-like
    degrees of freedom, so we expose the virial tensor.  ``external_stress``
    can be used for enthalpy-surface searches and ``fixstrain`` masks cell
    components, matching TSASE's public SSNEB API.
    """
    if stress is None:
        stress = atoms.get_stress()
    full = _as_full_stress(np.asarray(stress, dtype=float))
    if external_stress is not None:
        full = full + _as_full_stress(np.asarray(external_stress, dtype=float))
    virial = -float(atoms.get_volume()) * full
    if fixstrain is not None:
        virial = virial * np.asarray(fixstrain, dtype=float).reshape(3, 3)
    return virial


def tsase_lower_triangular_fixstrain() -> np.ndarray:
    """Return the cell-component mask expected by TSASE SSNEB.

    TSASE's SSNEB documentation requires the cell matrix to be lower
    triangular to avoid rigid rotation: ``a`` along x and ``b`` in the xy plane.
    Use this mask for GP training/prediction when the upper-triangular cell
    components should remain inactive.
    """
    return np.tril(np.ones((3, 3), dtype=float))


def to_tsase_lower_triangular(atoms, *, atol: float = 1e-10):
    """Return a copy whose cell is in TSASE's lower-triangular orientation.

    TSASE SSNEB exits if ``cell[0,1]``, ``cell[0,2]`` or ``cell[1,2]`` are
    non-zero.  This helper preserves fractional coordinates and the cell metric
    by replacing the cell with the Cholesky factor of ``cell @ cell.T``.
    """
    original_cell = np.asarray(atoms.cell.array, dtype=float)
    if np.allclose(
        original_cell[[0, 0, 1], [1, 2, 2]],
        0.0,
        atol=float(atol),
    ):
        return atoms.copy()
    gram = original_cell @ original_cell.T
    lower_cell = np.linalg.cholesky(gram)
    out = atoms.copy()
    scaled = atoms.get_scaled_positions(wrap=False)
    out.set_cell(lower_cell, scale_atoms=False)
    out.set_scaled_positions(scaled)
    return out


def atoms_to_gp_gradient(
    atoms,
    *,
    include_cell: bool = False,
    cell_scale: float = 1.0,
    external_stress: Optional[np.ndarray] = None,
    fixstrain: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return ``dE/dq`` for the generalized GP coordinate vector.

    Atomic components use ``dE/dR = -F``.  If cell components are enabled,
    ``q_cell = cell_scale * cell`` and the appended gradient is
    ``-virial / cell_scale``.
    """
    grad_pos = forces_to_energy_gradient(atoms)
    if not include_cell:
        return grad_pos.copy()
    scale = float(cell_scale)
    if scale == 0.0:
        raise ValueError("cell_scale must be non-zero")
    virial = cell_force_from_stress(
        atoms,
        external_stress=external_stress,
        fixstrain=fixstrain,
    )
    grad_cell = -virial.reshape(-1) / scale
    return np.concatenate([grad_pos, grad_cell])


@dataclass(frozen=True)
class SSNEBGPDataset:
    """Training arrays for a cell-aware SSNEB GP."""

    train: np.ndarray
    targets: np.ndarray
    gradients: np.ndarray


def atoms_to_gp_dataset(
    images: Sequence,
    *,
    include_cell: bool = True,
    cell_scale: float = 1.0,
    external_stress: Optional[np.ndarray] = None,
    fixstrain: Optional[np.ndarray] = None,
) -> SSNEBGPDataset:
    """Build stacked GP train/target/gradient arrays from evaluated images."""
    train = [
        atoms_to_gp_vector(
            atoms, include_cell=include_cell, cell_scale=cell_scale
        )
        for atoms in images
    ]
    targets = [float(atoms.get_potential_energy()) for atoms in images]
    gradients = [
        atoms_to_gp_gradient(
            atoms,
            include_cell=include_cell,
            cell_scale=cell_scale,
            external_stress=external_stress,
            fixstrain=fixstrain,
        )
        for atoms in images
    ]
    return SSNEBGPDataset(
        train=np.asarray(train, dtype=float),
        targets=np.asarray(targets, dtype=float),
        gradients=np.asarray(gradients, dtype=float),
    )


class CellAwareGPSurrogateCalculator(Calculator):
    """ASE-compatible GP calculator for TSASE SSNEB.

    TSASE's SSNEB operates on ASE ``Atoms`` objects and asks calculators for
    energy, atomic forces, and stress.  This calculator evaluates a GP trained
    on generalized coordinates ``[positions, cell_scale * cell]`` and converts
    predicted generalized gradients back to atomic forces plus stress.
    """

    implemented_properties = ["energy", "forces", "stress"]
    nolabel = True

    def __init__(
        self,
        *,
        gp,
        scaling_targets: float = 0.0,
        include_cell: bool = True,
        cell_scale: float = 1.0,
        finite_step: float = 1e-4,
        force_mode: str = "auto",
        index_constraints=None,
        external_stress: Optional[np.ndarray] = None,
        fixstrain: Optional[np.ndarray] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.gp = gp
        self.scaling_targets = float(scaling_targets)
        self.include_cell = bool(include_cell)
        self.cell_scale = float(cell_scale)
        if self.cell_scale == 0.0:
            raise ValueError("cell_scale must be non-zero")
        self.finite_step = float(finite_step)
        self.force_mode = str(force_mode).lower().replace("-", "_")
        if self.force_mode not in ("auto", "finite_difference", "analytic"):
            raise ValueError(
                "force_mode must be 'auto', 'finite_difference', or 'analytic'"
            )
        self.index_constraints = index_constraints
        self.external_stress = (
            None if external_stress is None
            else _as_full_stress(np.asarray(external_stress, dtype=float))
        )
        self.fixstrain = (
            None if fixstrain is None
            else np.asarray(fixstrain, dtype=float).reshape(3, 3)
        )

    def _vector(self, atoms) -> np.ndarray:
        return atoms_to_gp_vector(
            atoms,
            include_cell=self.include_cell,
            cell_scale=self.cell_scale,
        )

    def _active_vector(self, vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        vector = np.asarray(vector, dtype=float).reshape(-1)
        if self.index_constraints is None:
            idx = np.arange(vector.size, dtype=int)
            return vector.reshape(1, -1), idx
        idx = np.asarray(self.index_constraints, dtype=int).reshape(-1)
        return vector[idx].reshape(1, -1), idx

    def _predict_energy(self, active_vector: np.ndarray) -> float:
        out = self.gp.predict(
            test_fp=active_vector,
            uncertainty=False,
            energy_only=True,
        )
        return float(np.asarray(out["prediction"]).reshape(-1)[0]) + self.scaling_targets

    def _predict_gradient(self, vector: np.ndarray) -> tuple[float, np.ndarray, float, np.ndarray]:
        active_vector, active_idx = self._active_vector(vector)
        n = vector.size
        unc = 0.0
        gradient_std = np.zeros(n, dtype=float)

        use_grad = self.force_mode != "finite_difference" and bool(
            getattr(self.gp, "_use_grad_backend", True)
        )
        if self.force_mode == "analytic" and not use_grad:
            raise RuntimeError(
                "force_mode='analytic' requested but GP gradients are unavailable"
            )

        if use_grad:
            out = self.gp.predict(
                test_fp=active_vector,
                uncertainty=True,
                get_gradients=True,
            )
            energy = (
                float(np.asarray(out["prediction"]).reshape(-1)[0])
                + self.scaling_targets
            )
            if "uncertainty_with_reg" in out:
                unc = 2.0 * float(np.asarray(out["uncertainty_with_reg"]).reshape(-1)[0])
            grad_active = np.asarray(out["gradient"], dtype=float).reshape(-1)
            if "gradient_std" in out:
                gradient_std[active_idx] = np.asarray(
                    out["gradient_std"], dtype=float
                ).reshape(-1)
        else:
            energy = self._predict_energy(active_vector)
            n_active = active_vector.shape[1]
            h = self.finite_step
            plus = np.tile(active_vector, (n_active, 1))
            minus = np.tile(active_vector, (n_active, 1))
            diag = np.arange(n_active)
            plus[diag, diag] += h
            minus[diag, diag] -= h
            e_plus = np.asarray(
                self.gp.predict(
                    test_fp=plus, uncertainty=False, energy_only=True
                )["prediction"]
            ).reshape(-1)
            e_minus = np.asarray(
                self.gp.predict(
                    test_fp=minus, uncertainty=False, energy_only=True
                )["prediction"]
            ).reshape(-1)
            grad_active = (e_plus - e_minus) / (2.0 * h)

        gradient = np.zeros(n, dtype=float)
        gradient[active_idx] = grad_active
        return energy, gradient, unc, gradient_std

    def _split_gradient(self, atoms, gradient: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_pos = 3 * len(atoms)
        forces = -np.asarray(gradient[:n_pos], dtype=float).reshape(len(atoms), 3)
        if not self.include_cell:
            stress = np.zeros(6, dtype=float)
            return forces, stress

        grad_cell = np.asarray(gradient[n_pos:n_pos + 9], dtype=float).reshape(3, 3)
        force_q_cell = -grad_cell
        virial = force_q_cell * self.cell_scale
        if self.fixstrain is not None:
            virial = virial * self.fixstrain
        full_stress = -virial / float(atoms.get_volume())
        if self.external_stress is not None:
            full_stress = full_stress - self.external_stress
        return forces, _tsase_lower_stress_to_voigt(full_stress)

    def calculate(
        self,
        atoms=None,
        properties=("energy", "forces", "stress"),
        system_changes=all_changes,
    ):
        super().calculate(atoms, properties, system_changes)
        vector = self._vector(self.atoms)
        energy, gradient, uncertainty, gradient_std = self._predict_gradient(vector)
        forces, stress = self._split_gradient(self.atoms, gradient)
        force_uncertainty = float(
            np.max(gradient_std[:3 * len(self.atoms)], initial=0.0)
        )
        self.results = {
            "energy": energy,
            "forces": forces,
            "stress": stress,
            "uncertainty": uncertainty,
            "force_uncertainty": force_uncertainty,
        }


@dataclass(frozen=True)
class SSNEBGPFit:
    """Fitted cell-aware GP and the metadata needed for prediction."""

    gp: GaussianProcess
    target_shift: float
    dataset: SSNEBGPDataset
    include_cell: bool
    cell_scale: float
    index_constraints: Optional[np.ndarray] = None

    def make_calculator(
        self,
        *,
        force_mode: str = "auto",
        finite_step: float = 1e-4,
        index_constraints=None,
        external_stress: Optional[np.ndarray] = None,
        fixstrain: Optional[np.ndarray] = None,
    ) -> CellAwareGPSurrogateCalculator:
        return CellAwareGPSurrogateCalculator(
            gp=self.gp,
            scaling_targets=self.target_shift,
            include_cell=self.include_cell,
            cell_scale=self.cell_scale,
            finite_step=finite_step,
            force_mode=force_mode,
            index_constraints=(
                self.index_constraints
                if index_constraints is None
                else index_constraints
            ),
            external_stress=external_stress,
            fixstrain=fixstrain,
        )


def train_cell_aware_gp(
    images: Sequence,
    *,
    include_cell: bool = True,
    cell_scale: float = 1.0,
    external_stress: Optional[np.ndarray] = None,
    fixstrain: Optional[np.ndarray] = None,
    index_constraints=None,
    kernel_list: Optional[Iterable[dict]] = None,
    target_shift: Optional[float] = None,
    optimize_hyperparameters: bool = False,
    gp_kwargs: Optional[dict] = None,
) -> SSNEBGPFit:
    """Train a gradient GP on atom+cell SSNEB coordinates.

    This is the bridge from evaluated TSASE SSNEB images to a GP surrogate.
    It does not run ASE NEB; callers can attach ``fit.make_calculator()`` to
    TSASE images and let ``tsase.neb.ssneb`` do the solid-state NEB projection.
    """
    dataset = atoms_to_gp_dataset(
        images,
        include_cell=include_cell,
        cell_scale=cell_scale,
        external_stress=external_stress,
        fixstrain=fixstrain,
    )
    active_idx = (
        None
        if index_constraints is None
        else np.asarray(index_constraints, dtype=int).reshape(-1)
    )
    if active_idx is not None:
        dataset = SSNEBGPDataset(
            train=dataset.train[:, active_idx],
            targets=dataset.targets,
            gradients=dataset.gradients[:, active_idx],
        )
    shift = (
        float(np.max(dataset.targets))
        if target_shift is None
        else float(target_shift)
    )
    if kernel_list is None:
        if len(dataset.train) > 1:
            width = float(
                np.mean(
                    np.linalg.norm(
                        dataset.train[1:] - dataset.train[:-1], axis=1
                    )
                )
            )
        else:
            width = 1.0
        width = max(width, 0.1)
        energy_variance = float(np.std(dataset.targets) ** 2)
        force_variance = float((np.max(np.abs(dataset.gradients)) * width) ** 2)
        sigma_f = max(energy_variance, force_variance, 1e-3)
        kernel_list = [
            {
                "type": "gaussian",
                "width": width,
                "dimension": "single",
                "scaling": sigma_f,
            },
            {
                "type": "noise_multi",
                "hyperparameters": [0.005, 0.0005],
            },
        ]
    kwargs = dict(gp_kwargs or {})
    gp = GaussianProcess(
        train_fp=dataset.train,
        train_target=dataset.targets - shift,
        gradients=dataset.gradients,
        eval_gradients=True,
        kernel_list=list(kernel_list),
        regularization=kwargs.pop("regularization", 0.005),
        optimize_hyperparameters=optimize_hyperparameters,
        scale_data=kwargs.pop("scale_data", False),
        **kwargs,
    )
    if optimize_hyperparameters:
        gp.optimize_hyperparameters(global_opt=False)
    return SSNEBGPFit(
        gp=gp,
        target_shift=shift,
        dataset=dataset,
        include_cell=include_cell,
        cell_scale=float(cell_scale),
        index_constraints=active_idx,
    )


__all__ = [
    "SSNEBGPDataset",
    "SSNEBGPFit",
    "CellAwareGPSurrogateCalculator",
    "atoms_to_gp_dataset",
    "atoms_to_gp_gradient",
    "atoms_to_gp_vector",
    "cell_force_from_stress",
    "full_3x3_to_voigt_6_stress",
    "voigt_6_to_full_3x3_stress",
    "train_cell_aware_gp",
    "to_tsase_lower_triangular",
    "tsase_lower_triangular_fixstrain",
]
