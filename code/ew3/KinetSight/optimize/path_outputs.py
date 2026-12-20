"""Utilities for writing ML-NEB paths without corrupting endpoint metadata."""

from __future__ import annotations

from typing import Sequence

__all__ = [
    "clone_atoms_with_results",
    "clone_endpoint_with_results",
    "clone_path_with_true_endpoints",
]


def clone_atoms_with_results(atoms):
    """Copy an Atoms-like object while keeping its calculator/results."""
    cloned = atoms.copy()
    cloned.calc = getattr(atoms, "calc", None)
    return cloned


def clone_endpoint_with_results(endpoint, path_image=None):
    """Copy an endpoint and preserve its original calculator/results."""
    cloned = clone_atoms_with_results(endpoint)
    if (
        path_image is not None
        and hasattr(cloned, "info")
        and hasattr(path_image, "info")
    ):
        cloned.info.update(path_image.info)
    return cloned


def clone_path_with_true_endpoints(
    images: Sequence,
    initial_endpoint,
    final_endpoint,
) -> list:
    """Return path copies with endpoint calculators restored from true endpoints.

    During ML-NEB optimisation the endpoint images may otherwise carry GP/delta
    calculators. The path used for string evaluation and written to trajectory
    files should keep the original endpoint single-point results.
    """
    path = [clone_atoms_with_results(img) for img in images]
    if not path:
        return path

    path[0] = clone_endpoint_with_results(initial_endpoint, path[0])
    if len(path) > 1:
        path[-1] = clone_endpoint_with_results(final_endpoint, path[-1])
    return path
