from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np
from ase.geometry import find_mic


def minimum_image_delta(a, b, cell=None, pbc=None):
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if cell is not None and pbc is not None and np.any(pbc):
        delta = find_mic(delta, cell, pbc)[0]
    return delta


def positions_rmsd(
    a: Sequence[Sequence[float]],
    b: Sequence[Sequence[float]],
    dof_indices=None,
    cell=None,
    pbc=None,
) -> float:
    pa = np.asarray(a, dtype=float)
    pb = np.asarray(b, dtype=float)
    if pa.shape != pb.shape:
        raise ValueError(f"position shapes differ: {pa.shape} != {pb.shape}")
    delta = minimum_image_delta(pa, pb, cell, pbc).reshape(-1)
    if dof_indices is None:
        return float(np.sqrt(np.mean(np.sum(delta.reshape(-1, 3) ** 2, axis=1))))
    indices = np.asarray(dof_indices, dtype=int).reshape(-1)
    if indices.size == 0:
        return 0.0
    moving_atoms = np.unique(indices // 3).size
    return float(np.sqrt(np.sum(delta[indices] ** 2) / moving_atoms))


def atoms_rmsd(a, b, dof_indices=None) -> float:
    return positions_rmsd(
        a.get_positions(), b.get_positions(), dof_indices, a.cell, a.pbc
    )


def clip_positions(
    start_positions,
    candidate_positions,
    radius,
    dof_indices=None,
    max_atom_displacement=None,
    cell=None,
    pbc=None,
):
    start = np.asarray(start_positions, dtype=float)
    delta = minimum_image_delta(candidate_positions, start, cell, pbc)
    if dof_indices is not None:
        free_delta = np.zeros_like(delta).reshape(-1)
        indices = np.asarray(dof_indices, dtype=int).reshape(-1)
        free_delta[indices] = delta.reshape(-1)[indices]
        delta = free_delta.reshape(delta.shape)
        moving_atoms = np.unique(indices // 3).size
    else:
        moving_atoms = len(start)
    distance = float(np.sqrt(np.sum(delta * delta) / moving_atoms))
    max_displacement = float(np.linalg.norm(delta, axis=1).max())
    scale = min(1.0, float(radius) / distance) if distance else 1.0
    if max_atom_displacement and max_displacement > max_atom_displacement:
        scale = min(scale, float(max_atom_displacement) / max_displacement)
    return start + scale * delta, distance * scale, scale < 1.0


def free_fmax(atoms) -> float:
    try:
        forces = atoms.get_forces(apply_constraint=True)
    except TypeError:
        forces = atoms.get_forces()
    forces = np.asarray(forces, dtype=float).reshape(-1, 3)
    if forces.size == 0:
        return 0.0
    return float(np.sqrt(np.sum(forces * forces, axis=1)).max())


def min_positions_rmsd(
    positions: Sequence[Sequence[float]],
    existing_positions: Iterable[Sequence[Sequence[float]]],
    dof_indices=None,
    cell=None,
    pbc=None,
) -> float:
    values = [
        positions_rmsd(positions, old, dof_indices, cell, pbc)
        for old in existing_positions
    ]
    return min(values) if values else float("inf")


def select_uncertain_path_frame(
    frames: Sequence[Mapping[str, object]],
    *,
    start_positions: Sequence[Sequence[float]],
    existing_positions: Iterable[Sequence[Sequence[float]]],
    trust_radius: float,
    duplicate_rmsd: float,
    reference_fmax=float("inf"),
    energy_uncertainty_threshold=float("inf"),
    force_uncertainty_threshold=float("inf"),
    dof_indices=None,
    cell=None,
    pbc=None,
    max_atom_displacement=None,
) -> dict | None:
    """Pick the safest local frame with the lowest predicted force."""
    existing = [np.asarray(pos, dtype=float) for pos in existing_positions]
    best: dict | None = None
    best_fmax = float(reference_fmax)

    for index, frame in enumerate(frames):
        raw_positions = np.asarray(frame["positions"], dtype=float)
        raw_rmsd = positions_rmsd(
            start_positions, raw_positions, dof_indices, cell, pbc
        )
        if raw_rmsd > float(trust_radius):
            continue
        positions, rmsd_from_start, _ = clip_positions(
            start_positions,
            raw_positions,
            trust_radius,
            dof_indices,
            max_atom_displacement,
            cell,
            pbc,
        )
        min_rmsd = min_positions_rmsd(
            positions, existing, dof_indices, cell, pbc
        )
        if min_rmsd < float(duplicate_rmsd):
            continue
        energy_uncertainty = float(frame.get("uncertainty", 0.0))
        force_uncertainty = float(
            frame.get("force_uncertainty", energy_uncertainty)
        )
        predicted_fmax = float(frame.get("fmax", float("inf")))
        if energy_uncertainty > float(energy_uncertainty_threshold):
            continue
        if force_uncertainty > float(force_uncertainty_threshold):
            continue
        if predicted_fmax < best_fmax:
            best_fmax = predicted_fmax
            best = {
                "index": index,
                "positions": positions.tolist(),
                "uncertainty": energy_uncertainty,
                "force_uncertainty": force_uncertainty,
                "predicted_fmax": predicted_fmax,
                "selection_score": predicted_fmax,
                "rmsd_from_start": rmsd_from_start,
                "min_rmsd_to_existing": min_rmsd,
                "reason": "path_repair_min_predicted_fmax",
            }
    return best


def select_novel_path_frame(
    frames: Sequence[Mapping[str, object]],
    *,
    start_positions: Sequence[Sequence[float]],
    existing_positions: Iterable[Sequence[Sequence[float]]],
    trust_radius: float,
    duplicate_rmsd: float,
    dof_indices=None,
    cell=None,
    pbc=None,
    max_atom_displacement=None,
) -> dict | None:
    """Pick the most force-informative path frame outside the training set."""
    existing = [np.asarray(pos, dtype=float) for pos in existing_positions]
    best = None
    best_score = -float("inf")

    for index, frame in enumerate(frames):
        raw_positions = np.asarray(frame["positions"], dtype=float)
        raw_rmsd = positions_rmsd(
            start_positions, raw_positions, dof_indices, cell, pbc
        )
        if raw_rmsd > float(trust_radius):
            continue
        positions, rmsd_from_start, _ = clip_positions(
            start_positions,
            raw_positions,
            trust_radius,
            dof_indices,
            max_atom_displacement,
            cell,
            pbc,
        )
        min_rmsd = min_positions_rmsd(
            positions, existing, dof_indices, cell, pbc
        )
        if min_rmsd < float(duplicate_rmsd):
            continue
        force_uncertainty = float(
            frame.get("force_uncertainty", frame.get("uncertainty", 0.0))
        )
        if force_uncertainty > best_score:
            best_score = force_uncertainty
            best = {
                "index": index,
                "positions": positions.tolist(),
                "uncertainty": float(frame.get("uncertainty", 0.0)),
                "force_uncertainty": force_uncertainty,
                "predicted_fmax": float(frame.get("fmax", float("inf"))),
                "selection_score": force_uncertainty,
                "rmsd_from_start": rmsd_from_start,
                "min_rmsd_to_existing": min_rmsd,
                "reason": "novel_max_force_uncertainty",
            }
    return best


@dataclass
class RejectFallbackState:
    patience: int
    consecutive_rejects: int = 0

    def record_acceptance(self, accepted: bool) -> bool:
        if accepted:
            self.consecutive_rejects = 0
            return False
        self.consecutive_rejects += 1
        return self.patience > 0 and self.consecutive_rejects >= self.patience

    def reset_after_fallback(self) -> None:
        self.consecutive_rejects = 0


def choose_fallback_anchor(initial, best, checkpoint, fallback_tail=None):
    if fallback_tail is not None:
        return fallback_tail, "fallback_tail"
    if checkpoint is not None:
        return checkpoint, "checkpoint_2xfmax"
    if best is not None:
        return best, "best_true"
    return initial, "initial"
