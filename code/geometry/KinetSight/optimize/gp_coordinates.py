"""Shared coordinate helpers for GP surrogate models."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np


def free_dofs(atoms) -> np.ndarray:
    """Cartesian coordinate indices of mobile atoms, in ASE atom order."""
    from ase.constraints import FixAtoms

    mobile = np.ones(len(atoms), dtype=bool)
    for constraint in atoms.constraints:
        if not isinstance(constraint, FixAtoms):
            raise NotImplementedError(f"Expected FixAtoms, got {type(constraint).__name__}")
        mobile[constraint.get_indices()] = False
    return np.arange(3 * len(atoms)).reshape(-1, 3)[mobile].ravel()


def copy_atoms(atoms: Any) -> Any:
    """Return an independent Atoms-like object."""

    if not hasattr(atoms, "copy"):
        raise TypeError("atoms object must provide copy()")
    return atoms.copy()


def flatten_positions(
    atoms: Any,
    active_dof_indices: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Return flattened atom positions, optionally restricted to active DOFs."""

    if not hasattr(atoms, "get_positions"):
        raise TypeError("atoms object must provide get_positions()")
    flat = np.asarray(atoms.get_positions(), dtype=float).reshape(-1)
    if active_dof_indices is None:
        return flat.copy()
    return flat[np.asarray(active_dof_indices, dtype=int).reshape(-1)]


def atoms_from_gp_vector(
    reference_atoms: Any,
    vector: Sequence[float],
    active_dof_indices: Optional[Sequence[int]] = None,
) -> Any:
    """Return a copy of ``reference_atoms`` with GP coordinates applied."""

    atoms = copy_atoms(reference_atoms)
    positions = np.asarray(atoms.get_positions(), dtype=float)
    flat = positions.reshape(-1)
    values = np.asarray(vector, dtype=float).reshape(-1)
    if active_dof_indices is None:
        if values.size != flat.size:
            raise ValueError(
                f"candidate geometry has {values.size} DOFs, expected {flat.size}"
            )
        flat[:] = values
    else:
        active = np.asarray(active_dof_indices, dtype=int).reshape(-1)
        if values.size != active.size:
            raise ValueError(
                f"candidate geometry has {values.size} active DOFs, "
                f"expected {active.size}"
            )
        flat[active] = values
    atoms.set_positions(flat.reshape(positions.shape))
    return atoms


def forces_to_energy_gradient(
    atoms: Any,
    active_dof_indices: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Return flattened ``dE/dR`` from forces."""

    if not hasattr(atoms, "get_forces"):
        raise TypeError("atoms object must provide get_forces()")
    grad = -np.asarray(atoms.get_forces(), dtype=float).reshape(-1)
    if active_dof_indices is None:
        return grad.copy()
    return grad[np.asarray(active_dof_indices, dtype=int).reshape(-1)]


def max_force_norm(forces: Sequence[Sequence[float]]) -> float:
    """Return the largest per-atom force norm."""

    arr = np.asarray(forces, dtype=float).reshape(-1, 3)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.sum(arr * arr, axis=1)).max())


def positions_rmsd(
    a: Sequence[Sequence[float]],
    b: Sequence[Sequence[float]],
) -> float:
    """Return RMS displacement between two position arrays."""

    pa = np.asarray(a, dtype=float)
    pb = np.asarray(b, dtype=float)
    if pa.shape != pb.shape:
        raise ValueError(f"position shapes differ: {pa.shape} != {pb.shape}")
    diff = pa - pb
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def atoms_rmsd(a: Any, b: Any) -> float:
    """Return RMS displacement between two Atoms-like objects."""

    return positions_rmsd(a.get_positions(), b.get_positions())


__all__ = [
    "free_dofs",
    "atoms_from_gp_vector",
    "copy_atoms",
    "flatten_positions",
    "forces_to_energy_gradient",
    "max_force_norm",
    "positions_rmsd",
    "atoms_rmsd",
]
