from __future__ import annotations
import datetime
import csv
import inspect
import json
import os
import shutil
from typing import List, Optional, Sequence, Union

import numpy as np
from ase import Atoms
from ase.io import read, write
from ase.io.trajectory import TrajectoryWriter
from ase.optimize import MDMin
from ase.calculators.calculator import Calculator, all_changes
from ase.geometry import find_mic
try:
    from ase.mep import NEB, NEBTools  # type: ignore
except ImportError:  # pragma: no cover
    from ase.neb import NEB, NEBTools  # type: ignore

# parallel helpers: keep working on single-process setups too
try:
    from ase.parallel import parprint, world, parallel_function  # type: ignore
except ImportError:  # pragma: no cover
    def parprint(*a, **kw):  # type: ignore
        print(*a, **kw)
    world = None

    def parallel_function(f):  # type: ignore
        return f


# --------------------------------------------------------------------------- #
# Internal imports                                                            #
# --------------------------------------------------------------------------- #

from ..regression import GaussianProcess
from .early_stopping import (
    EarlyStopper,
    MaxUncertaintyStopper,
    EnergyAboveMaxStopper,
)
from .acquisitions import (
    ACQ_DESCRIPTIONS,
    apply_repeat_guard,
    pick_acquisition,
)
from .path_outputs import (
    clone_atoms_with_results,
    clone_endpoint_with_results,
    clone_path_with_true_endpoints,
)
from .gp_coordinates import atoms_rmsd, free_dofs, forces_to_energy_gradient, max_force_norm


# --------------------------------------------------------------------------- #
# Small helpers                                                               #
# --------------------------------------------------------------------------- #


def _get_energy(atoms, force_consistent: Optional[bool]) -> float:
    """Call ``get_potential_energy`` while tolerating the removal of the
    ``force_consistent`` kwarg in ASE 3.24.

    The sniff is done once per call (cheap; ``inspect.signature`` is
    cached internally by Python).
    """
    try:
        sig = inspect.signature(atoms.get_potential_energy)
        if "force_consistent" in sig.parameters and force_consistent is not None:
            return float(atoms.get_potential_energy(
                force_consistent=force_consistent
            ))
    except (TypeError, ValueError):
        pass
    return float(atoms.get_potential_energy())


def _read_endpoint_images(endpoint):
    """Read endpoint images while preserving stored single-point results."""

    if isinstance(endpoint, Atoms):
        return [clone_atoms_with_results(endpoint)]
    images = read(endpoint, "-1:")
    return [clone_atoms_with_results(atoms) for atoms in images]


def _mic_reference_data(reference_atoms):
    if reference_atoms is None:
        return None, None, None
    return (
        np.asarray(reference_atoms.get_positions(), dtype=float).copy(),
        np.asarray(reference_atoms.cell, dtype=float).copy(),
        np.asarray(reference_atoms.pbc, dtype=bool).copy(),
    )


def _gp_mic_reference(mic: bool, initial_endpoint):
    """Return the MIC reference for GP coordinates.

    KinetSight uses one coordinate convention: when NEB interpolation uses MIC,
    GP fingerprints are mapped to the nearest image of the initial endpoint.
    """
    if not mic:
        return None
    return initial_endpoint


def _resolve_mlp_delta_config(interpolation, mlp_calculator, mlp_initial: bool):
    """Resolve MLP baseline and optional MLP initial-path controls.

    ``mlp_calculator`` supplies the MLP baseline for delta learning.
    ``mlp_initial=True`` also uses that calculator for a cheap MLP pre-NEB.

    The old ``interpolation=<calculator>`` form is kept as a compatibility
    alias for ``mlp_calculator=<calculator>, mlp_initial=True``.
    """
    legacy_mlp_initial = False
    if isinstance(interpolation, Calculator):
        legacy_mlp_initial = True
        if mlp_calculator is None:
            mlp_calculator = interpolation
        interpolation = "linear"

    if bool(mlp_initial) and mlp_calculator is None:
        raise ValueError("mlp_initial=True requires mlp_calculator=<calc>.")

    user_path = None
    if interpolation not in ("linear", "idpp"):
        user_path = interpolation
        interpolation = "linear"

    use_mlp_initial = bool(mlp_initial) or legacy_mlp_initial
    mlp_init_calc = mlp_calculator if use_mlp_initial else None
    delta_calc = mlp_calculator
    return interpolation, user_path, mlp_init_calc, delta_calc


def _positions_to_gp_frame(
    positions: np.ndarray,
    mic_reference_positions: Optional[np.ndarray] = None,
    mic_cell: Optional[np.ndarray] = None,
    mic_pbc: Optional[np.ndarray] = None,
) -> np.ndarray:
    positions = np.asarray(positions, dtype=float)
    if mic_reference_positions is None:
        return positions.copy()

    positions = positions.reshape(-1, 3)
    reference = np.asarray(mic_reference_positions, dtype=float).reshape(-1, 3)
    if reference.shape != positions.shape:
        raise ValueError(
            "MIC GP reference and positions must have the same atom count"
        )
    pbc = np.asarray(mic_pbc, dtype=bool)
    if pbc.size == 0 or not np.any(pbc):
        return positions.copy()

    mic_disp, _ = find_mic(positions - reference, mic_cell, pbc)
    return reference + mic_disp


def _flat_positions_for_gp(
    atoms,
    mic_reference_positions: Optional[np.ndarray] = None,
    mic_cell: Optional[np.ndarray] = None,
    mic_pbc: Optional[np.ndarray] = None,
) -> np.ndarray:
    positions = _positions_to_gp_frame(
        atoms.get_positions(),
        mic_reference_positions=mic_reference_positions,
        mic_cell=mic_cell,
        mic_pbc=mic_pbc,
    )
    return positions.reshape(-1)


def ase_to_kinetsight(
    list_atoms: List[Atoms],
    mic_reference: Optional[Atoms] = None,
) -> dict:
    """Pack an ASE trajectory into training lists for the ML-NEB GP.

    Returns a dict with keys: ``list_train``, ``list_targets``,
    ``list_gradients``, ``images``, ``constraints``, ``num_atoms``.

    Items in ``list_train`` and ``list_gradients`` are 1-D numpy arrays
    (not Python lists) so that ``np.array(list_train)`` stacks them in
    O(N) without a redundant list->numpy round-trip.
    """
    if not list_atoms:
        raise ValueError("ase_to_kinetsight: empty trajectory")
    list_train: List[np.ndarray] = []
    list_targets: List[float] = []
    list_gradients: List[np.ndarray] = []
    images: List[Atoms] = []
    mic_reference_positions, mic_cell, mic_pbc = _mic_reference_data(
        mic_reference
    )
    for atoms in list_atoms:
        list_train.append(
            _flat_positions_for_gp(
                atoms,
                mic_reference_positions=mic_reference_positions,
                mic_cell=mic_cell,
                mic_pbc=mic_pbc,
            )
        )
        list_targets.append(_get_energy(atoms, force_consistent=None))
        list_gradients.append(forces_to_energy_gradient(atoms))
        images.append(atoms)
    ref = list_atoms[0]
    constraints = list(ref.constraints) if ref.constraints else []
    return {
        "list_train": list_train,
        "list_targets": list_targets,
        "list_gradients": list_gradients,
        "images": images,
        "constraints": constraints,
        "num_atoms": len(ref),
    }


def array_to_ase(input_array: np.ndarray, num_atoms: int) -> np.ndarray:
    """Reshape a flat position vector back into (N, 3)."""
    return np.asarray(input_array, dtype=float).reshape(num_atoms, 3)


def get_fmax(gradients_flatten: np.ndarray) -> np.ndarray:
    """Return per-frame max |force| (``-gradient``) per atom."""
    forces_flatten = -np.asarray(gradients_flatten, dtype=float)
    list_fmax = np.zeros((len(forces_flatten), 1))
    for j, f in enumerate(forces_flatten):
        list_fmax[j] = max_force_norm(np.reshape(f, (-1, 3)))
    return list_fmax


def _print_time() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# --------------------------------------------------------------------------- #
# Diagnostic timing & banner helpers                                          #
# --------------------------------------------------------------------------- #


import time as _time
from contextlib import contextmanager




@contextmanager
def _stopwatch(target: dict, key: str):
    """Record wall-clock seconds for ``key`` into ``target`` (a dict)."""
    t0 = _time.perf_counter()
    try:
        yield
    finally:
        target[key] = target.get(key, 0.0) + (_time.perf_counter() - t0)


def _hb(self, label: str) -> None:
    """Print a real-time heartbeat line.

    Format: ``[hb HH:MM:SS  +Ds / iterSs / runSs] <label>`` where Ds is the
    wall-clock since the previous heartbeat, iterSs is the elapsed time of
    the current BO iter, and runSs is the elapsed time of the whole ``run()``
    call. Gated by ``self.diagnostics``.
    """
    if not getattr(self, "diagnostics", True):
        return
    now = _time.perf_counter()
    last = getattr(self, "_t_last_hb", None)
    iter_start = getattr(self, "_t_iter_start", now)
    run_start = getattr(self, "_t_run_start", now)
    delta = now - last if last is not None else 0.0
    self._t_last_hb = now
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    model_eval_count = getattr(
        getattr(self, "delta_calc", None), "model_evaluations", None
    )
    model_eval_text = (
        "" if model_eval_count is None
        else f" [mace_evals={int(model_eval_count)}]"
    )
    msg = (f"[hb {ts}  +{delta:7.2f}s / iter {now - iter_start:8.2f}s / "
           f"run {now - run_start:8.2f}s] {label}{model_eval_text}")
    parprint(msg)
    try:
        sys.stdout.flush()
    except Exception:
        pass


def _format_seconds(s: float) -> str:
    """Pretty-print a duration. Sub-millisecond values are rounded up to 0.001."""
    if s >= 60.0:
        m, s2 = divmod(s, 60.0)
        return f"{int(m):d}m{s2:6.3f}s"
    return f"{s:8.3f}s"


def _normalize_ml_cycles_limit(value: int) -> int:
    """Validate the maximum number of surrogate NEB cycles per BO iteration."""
    limit = int(value)
    if limit < 1:
        raise ValueError("ml_cycles_limit must be at least 1")
    return limit


def _normalize_positive_steps(value: int, name: str) -> int:
    """Validate a positive step budget."""
    steps = int(value)
    if steps < 1:
        raise ValueError(f"{name} must be at least 1")
    return steps


def _normalize_spring_mode(value: str) -> str:
    """Return the canonical ML-NEB spring-distribution mode."""
    key = str(value).strip().lower().replace("-", "_")
    aliases = {
        "normal": "uniform",
        "standard": "uniform",
        "neb": "uniform",
        "ew": "energy_weighted",
        "ew_neb": "energy_weighted",
        "energyweighted": "energy_weighted",
    }
    key = aliases.get(key, key)
    if key not in ("uniform", "energy_weighted"):
        raise ValueError(
            "spring_mode must be 'uniform' or 'energy_weighted', "
            f"got {value!r}"
        )
    return key


def _energy_weighted_spring_constants(
    energies: Sequence[float],
    k_min: float,
    k_max: float,
) -> List[float]:
    """Calculate one energy-weighted spring constant per path segment.

    The higher-energy image adjoining each segment defines its energy.  Above
    the lower endpoint energy, the spring constant increases linearly from
    ``k_min`` to ``k_max`` at the current interior path maximum.  Segments at
    or below the endpoint reference retain ``k_min``.  This matches the eON
    ``WeightedSpring`` implementation of the EW-NEB distribution introduced
    by Asgeirsson et al., JCTC 17, 4929 (2021).
    """
    values = np.asarray(energies, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("energies must contain at least two path images")

    k_lower = float(k_min)
    k_upper = float(k_max)
    if not np.isfinite(k_lower) or k_lower <= 0.0:
        raise ValueError("k_min must be a positive finite number")
    if not np.isfinite(k_upper) or k_upper < k_lower:
        raise ValueError("k_max must be finite and greater than or equal to k_min")

    result = np.full(values.size - 1, k_lower, dtype=float)
    finite = np.isfinite(values)
    if not finite[0] or not finite[-1]:
        return result.tolist()

    finite_interior = finite[1:-1]
    if not np.any(finite_interior):
        return result.tolist()

    reference_energy = min(float(values[0]), float(values[-1]))
    maximum_energy = float(np.max(values[1:-1][finite_interior]))
    energy_range = maximum_energy - reference_energy
    if energy_range <= np.finfo(float).eps:
        return result.tolist()

    segment_energies = np.maximum(values[:-1], values[1:])
    valid = np.isfinite(segment_energies) & (segment_energies > reference_energy)
    weights = np.zeros_like(segment_energies)
    weights[valid] = np.clip(
        (segment_energies[valid] - reference_energy) / energy_range,
        0.0,
        1.0,
    )
    result[valid] = k_lower + weights[valid] * (k_upper - k_lower)
    return result.tolist()


class _EnergyWeightedNEBMethod:
    """Update EW springs from ASE's already evaluated NEB state."""

    def __init__(self, neb, delegate):
        self.neb = neb
        self.delegate = delegate

    def get_tangent(self, state, spring1, spring2, image_index):
        self.neb._prepare_energy_weighted_springs(state)
        self.neb._sync_energy_weighted_spring(
            spring1, state, segment_index=image_index - 1
        )
        self.neb._sync_energy_weighted_spring(
            spring2, state, segment_index=image_index
        )
        return self.delegate.get_tangent(
            state, spring1, spring2, image_index
        )

    def add_image_force(self, *args, **kwargs):
        return self.delegate.add_image_force(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.delegate, name)


class EnergyWeightedNEB(NEB):
    """ASE NEB that updates EW springs without a second calculator pass."""

    def __init__(self, images, *, k: float, k_max: float, **kwargs):
        self.k_min = float(k)
        self.k_max = float(k_max)
        initial_k = _energy_weighted_spring_constants(
            np.zeros(len(images)), self.k_min, self.k_max
        )
        super().__init__(images, k=initial_k, **kwargs)
        self.energy_weighted_k = list(initial_k)
        self.energy_weighted_energies = None
        self._energy_weighted_updated = False
        self._energy_weighted_endpoint_energies = None
        self._energy_weighted_endpoint_calculators = None
        self.neb_method = _EnergyWeightedNEBMethod(self, self.neb_method)

    def update_energy_weighted_springs(
        self, energies: Optional[Sequence[float]] = None,
    ) -> List[float]:
        # The optional fallback keeps this public helper useful outside an ASE
        # force call.  The optimisation path passes ``NEBState.energies`` and
        # therefore performs no extra calculator evaluation.
        if energies is None:
            energies = [
                _get_energy(image, force_consistent=None)
                for image in self.images
            ]
        spring_constants = _energy_weighted_spring_constants(
            energies, self.k_min, self.k_max
        )
        # ASE's NEB methods read ``self.k`` while assembling spring forces.
        self.k = list(spring_constants)
        self.energy_weighted_k = list(spring_constants)
        self.energy_weighted_energies = [
            float(energy) for energy in energies
        ]
        return spring_constants

    def _uses_aseneb_method(self) -> bool:
        return str(getattr(self, "method", "aseneb")).lower() == "aseneb"

    def _prepare_energy_weighted_springs(self, state) -> None:
        if self._energy_weighted_updated:
            return
        energies = np.asarray(state.energies, dtype=float).copy()
        if self._uses_aseneb_method():
            endpoint_energies = self._energy_weighted_endpoint_energies
            if endpoint_energies is None:
                raise RuntimeError(
                    "EW-NEB endpoint energies were not initialized"
                )
            energies[0], energies[-1] = endpoint_energies
            state.energies[0], state.energies[-1] = endpoint_energies
        self.update_energy_weighted_springs(energies)
        self._energy_weighted_updated = True

    def _sync_energy_weighted_spring(
        self, spring, state, *, segment_index: int,
    ) -> None:
        # ``spring1`` is built before the method hook on the first image, and
        # later spring objects may still carry the previous iteration's k.
        spring.energy1 = float(state.energies[segment_index])
        spring.energy2 = float(state.energies[segment_index + 1])
        spring.k = float(self.k[segment_index])

    def get_forces(self):
        # ASE's ``aseneb`` method deliberately skips endpoint evaluations.
        # Cache those two fixed energies, but invalidate the cache whenever an
        # interpolation or caller replaces either endpoint calculator.
        endpoint_calculators = (
            getattr(self.images[0], "calc", None),
            getattr(self.images[-1], "calc", None),
        )
        cached_calculators = self._energy_weighted_endpoint_calculators
        calculators_changed = (
            cached_calculators is None
            or any(
                current is not cached
                for current, cached in zip(
                    endpoint_calculators, cached_calculators
                )
            )
        )
        if self._uses_aseneb_method() and calculators_changed:
            self._energy_weighted_endpoint_energies = (
                float(self.images[0].get_potential_energy()),
                float(self.images[-1].get_potential_energy()),
            )
            self._energy_weighted_endpoint_calculators = endpoint_calculators
        self._energy_weighted_updated = False
        return super().get_forces()


def _print_run_config(self, fmax, unc_convergence, steps, ml_steps, dt,
                      max_step, sequential, full_output, acquisition,
                      acquisition_repeat_guard, acquisition_repeat_limit,
                      acquisition_repeat_rms_threshold,
                      early_stoppers, gp_eval_gradients_active,
                      adaptive_ml_budget, ml_cycles_limit,
                      uncertainty_gated_ml_steps,
                      full_ml_uncertainty, mid_ml_uncertainty,
                      mid_uncertainty_ml_steps,
                      high_uncertainty_ml_steps) -> None:
    """Print the configuration banner at the start of ``MLNEB.run``."""
    bar = "=" * 80
    parprint(bar)
    parprint("ML-NEB run() configuration")
    parprint(bar)

    acq_key = (
        acquisition.lower()
        if isinstance(acquisition, str)
        else "uncertainty_then_ucb"
    )
    acq_desc = ACQ_DESCRIPTIONS.get(acq_key, "(unknown acquisition)")
    parprint(f"  Acquisition function     : {acq_key}")
    parprint(f"      └─ rule              : {acq_desc}")
    parprint(f"  Acquisition repeat guard : {acquisition_repeat_guard}")
    if acquisition_repeat_guard:
        parprint(
            "      └─ structural rule    : "
            f"{acquisition_repeat_limit} consecutive structures within "
            f"{acquisition_repeat_rms_threshold:.4f} A RMSD"
        )

    parprint(f"  Convergence (real fmax)  : {fmax} eV/A")
    parprint(f"  Convergence (path 2s)    : {unc_convergence} eV")
    parprint(
        "  Max BO iterations        : "
        f"{'unlimited' if steps is None else steps}"
    )
    parprint(f"  Inner ML steps (ml_steps): {ml_steps}")
    parprint(f"  Inner ML cycle limit     : {ml_cycles_limit}")
    parprint(f"  Adaptive ML budget       : {adaptive_ml_budget}")
    parprint(f"  Uncertainty-gated ML     : {uncertainty_gated_ml_steps}")
    if uncertainty_gated_ml_steps:
        parprint(
            "      └─ full budget if 2s <= "
            f"{full_ml_uncertainty:.4f} eV; mid budget if 2s <= "
            f"{mid_ml_uncertainty:.4f} eV"
        )
        parprint(
            "      └─ mid/high budgets  : "
            f"{mid_uncertainty_ml_steps}/{high_uncertainty_ml_steps} steps"
        )
    parprint(f"  MDMin dt                 : {dt}")
    parprint(f"  Sequential mode          : {sequential}")
    parprint(f"  full_output (per-MDMin)  : {full_output}")
    parprint(f"  Number of images         : {self.n_images}")
    parprint(f"  Spring mode              : {self.spring_mode}")
    if self.spring_mode == "energy_weighted":
        parprint(
            "  Spring constant range    : "
            f"{self.spring} -> {self.spring_max}"
        )
    else:
        parprint(f"  Spring constant          : {self.spring}")
    parprint(f"  Initial path distance    : {self.d_start_end:.6f} A")
    parprint(f"  Endpoint energies        : "
             f"E_initial={self.energy_is:.6f}  E_final={self.energy_fs:.6f}")
    parprint(f"  Constraint mask          : "
             f"{'None (all DOFs free)' if self.index_mask is None else f'{len(self.index_mask)} free DOF indices'}")

    parprint(f"  GP eval_gradients flag   : {gp_eval_gradients_active}")
    parprint(f"  GP grad-aug covariance   : "
             f"{'YES (RBFKernelGrad / MultitaskGaussianLikelihood)' if gp_eval_gradients_active else 'NO (value-only RBF, gradients ignored)'}")
    parprint(f"  GP force evaluation      : {self.gp_force_mode}")
    parprint(f"  GP hyperparameter opt    : {self.gp_optimizer}")
    parprint(f"  GP optimizer max iter    : {self.gp_optimizer_max_iter}")

    parprint("  Early stoppers           :")
    if not early_stoppers:
        parprint("      └─ (none)")
    for st in early_stoppers:
        params = []
        for p in ("max_step", "margin"):
            if hasattr(st, p):
                params.append(f"{p}={getattr(st, p)}")
        rb = "rollback=ON" if getattr(st, "rollback_on_step", False) else "rollback=OFF"
        params.append(rb)
        parprint(f"      └─ {getattr(st, 'name', type(st).__name__)} "
                 f"({', '.join(params)})")
    parprint(bar)


def _print_iter_diagnostics(self, iter_idx: int, n_train: int,
                            timings: dict, gp_kernel_list,
                            ml_cycles_used: int, mdmin_steps: int,
                            inner_stop_reason: str, picked_idx: int) -> None:

    parprint("")
    parprint(f"[BO iteration {iter_idx}] timing breakdown")
    for label, key in [
        ("GP training (covariance fit)", "gp"),
        ("Inner NEB loop (MDMin total)", "inner"),
        ("  └─ avg per MDMin step",      "inner_avg"),
        ("Acquisition function",         "acq"),
        ("Real calculator (e.g. VASP)",  "real"),
        ("Bookkeeping (CSV+traj+print)", "io"),
        ("TOTAL iteration",              "total"),
    ]:
        v = timings.get(key, None)
        if v is None:
            continue
        parprint(f"      {label:32s} {_format_seconds(v)}")

    parprint(
        f"      ML cycles used                   : {ml_cycles_used}  "
        f"(0=initial path, 1=last predicted path)"
    )
    parprint(f"      MDMin steps performed            : {mdmin_steps}")
    parprint(f"      Inner-loop exit reason           : {inner_stop_reason}")
    parprint(
        f"      Acquisition picked image         : {picked_idx} "
        f"(out of {self.n_images}; interior idx={picked_idx - 1})"
    )
    parprint(f"      GP training-set size             : {n_train}")
    parprint(f"      GP optimised kernel              : {gp_kernel_list}")

    if self.uncertainty_path.size > 0 and self.e_path.size > 0:
        parprint("      Predicted MEP (per-image diagnostics):")
        parprint("          idx |   E (eV)    | fmax (GP) |  2s unc (eV)")
        for i in range(len(self.e_path)):
            try:
                f_i = (self.images[i].get_forces() ** 2).sum(axis=1).max() ** 0.5
            except Exception:
                f_i = float("nan")
            parprint(
                f"          {i:3d} | {self.e_path[i]:11.5f} | "
                f"{f_i:9.4f} | {self.uncertainty_path[i]:12.6f}"
            )
    parprint("")


def print_info_neb(self) -> None:
    """Record the current iteration and print its barriers and force residual."""
    interior = self.uncertainty_path[1:-1]
    peak, mean = (interior.max(), interior.mean()) if interior.size else (0., 0.)
    values = np.round([self.energy_forward, self.energy_backward, peak, mean], 5)
    row = np.array([[self.iter, *values, np.round(self.max_abs_forces, 6)]])
    if self.iter == 0 or self.tab_neb is None:
        self.tab_neb = row
    else:
        self.tab_neb = np.vstack((self.tab_neb, row))
    parprint(
        f"{_print_time()}  step {self.iter}  "
        f"barriers (forward/reverse) {values[0]:.5f}/{values[1]:.5f} eV  "
        f"uncertainty (max/mean) {peak:.5f}/{mean:.5f} eV  "
        f"fmax {self.max_abs_forces:.6f} eV/Ang"
    )


def _get_atoms_energy_forces(atoms):
    energy = None
    forces = None
    try:
        energy = float(atoms.get_potential_energy())
    except Exception:
        res = getattr(getattr(atoms, "calc", None), "results", {}) or {}
        if "energy" in res:
            energy = float(res["energy"])

    try:
        try:
            forces = np.asarray(atoms.get_forces(apply_constraint=False), dtype=float)
        except TypeError:
            forces = np.asarray(atoms.get_forces(), dtype=float)
    except Exception:
        res = getattr(getattr(atoms, "calc", None), "results", {}) or {}
        if "forces" in res:
            forces = np.asarray(res["forces"], dtype=float)

    return energy, forces


def _freeze_path_results(images):
    """Return path copies with energy/forces frozen into SinglePointCalculator."""
    try:
        from ase.calculators.singlepoint import SinglePointCalculator
    except Exception:  # pragma: no cover - only used in stripped test envs
        SinglePointCalculator = None

    frozen = []
    for img in images:
        out = clone_atoms_with_results(img)
        energy, forces = _get_atoms_energy_forces(img)
        if SinglePointCalculator is not None and energy is not None and forces is not None:
            out.calc = SinglePointCalculator(out, energy=energy, forces=forces)
        frozen.append(out)
    return frozen


def _append_path_history_csv(self, output_images) -> None:
    """Append per-image path energies and forces for plotting."""
    if not output_images:
        return
    path_id = int(getattr(self, "_path_history_index", 0))
    self._path_history_index = path_id + 1

    s_values = getattr(self, "s", None)
    if s_values is None or len(s_values) != len(output_images):
        s_values = [float(i) for i in range(len(output_images))]
    else:
        s_values = [float(x) for x in s_values]

    path = "path_history.csv"
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as handle:
        writer = csv.writer(handle)
        if write_header:
            writer.writerow([
                "path_id",
                "image_index",
                "path_distance_ang",
                "energy_ev",
                "fmax_ev_per_ang",
                "force_norm_ev_per_ang",
                "uncertainty_ev",
                "delta_residual_ev",
                "forces_json",
            ])
        for idx, img in enumerate(output_images):
            energy, forces = _get_atoms_energy_forces(img)
            if forces is None:
                fmax = ""
                force_norm = ""
                forces_json = ""
            else:
                forces_2d = np.asarray(forces, dtype=float).reshape(-1, 3)
                norms = np.linalg.norm(forces_2d, axis=1)
                fmax = float(np.max(norms)) if len(norms) else 0.0
                force_norm = float(np.linalg.norm(forces_2d))
                forces_json = json.dumps(forces_2d.tolist(), separators=(",", ":"))
            writer.writerow([
                path_id,
                idx,
                s_values[idx],
                "" if energy is None else float(energy),
                fmax,
                force_norm,
                getattr(img, "info", {}).get("uncertainty", ""),
                getattr(img, "info", {}).get("delta_residual", ""),
                forces_json,
            ])


def store_trajectory_neb(self) -> None:
    """Append the just-acquired structure + the current path to disk."""
    if not getattr(self, "_last_acquisition_reused", False):
        TrajectoryWriter(
            atoms=self.ase_ini, filename="./training_set.traj", mode="a"
        ).write()
    output_images = clone_path_with_true_endpoints(
        self.images, self.initial_endpoint, self.final_endpoint
    )
    output_images = _freeze_path_results(output_images)
    write("predict_neb_path.traj", output_images)
    for img in output_images:
        TrajectoryWriter(
            atoms=img, filename="path_history.traj", mode="a"
        ).write()
    _append_path_history_csv(self, output_images)



# --------------------------------------------------------------------------- #
# ASECalc: ASE Calculator that wraps a trained GP                              #
# --------------------------------------------------------------------------- #


class ASECalc(Calculator):
    """ASE calculator that evaluates energy + forces via a trained GP.

    Parameters
    ----------
    gp : GaussianProcess
        Trained BoTorch-backed GP.
    index_constraints : array-like or None
        Index mask of free DOFs (from ``free_dofs``). When provided,
        predictions are made on the masked subspace and forces on frozen
        coords are zeroed.
    scaling_targets : float, default 0.0
        Constant energy offset added to GP predictions (typically
        ``np.max(list_targets)`` used as a prior shift during training).
    finite_step : float, default 1e-4
        Step size for finite-difference force estimate.
    force_mode : {"auto", "finite_difference", "analytic"}, default "auto"
        How to obtain ML-NEB forces from the GP. ``auto`` uses analytic
        gradients when the gradient backend is active and otherwise falls
        back to finite differences. ``finite_difference`` mirrors legacy implementation's
        original ASE calculator behavior.
    """

    implemented_properties = ["energy", "forces"]
    nolabel = True

    def __init__(
        self,
        gp: GaussianProcess,
        index_constraints=None,
        scaling_targets: float = 0.0,
        finite_step: float = 1e-4,
        force_mode: str = "auto",
        mic_reference_positions: Optional[np.ndarray] = None,
        mic_cell: Optional[np.ndarray] = None,
        mic_pbc: Optional[np.ndarray] = None,
        **kwargs,
    ):
        Calculator.__init__(self, **kwargs)
        self.gp = gp
        self.index_constraints = index_constraints
        self.scaling_targets = float(scaling_targets)
        self.finite_step = float(finite_step)
        self.force_mode = str(force_mode).lower().replace("-", "_")
        self.mic_reference_positions = (
            None if mic_reference_positions is None
            else np.asarray(mic_reference_positions, dtype=float).copy()
        )
        self.mic_cell = (
            None if mic_cell is None
            else np.asarray(mic_cell, dtype=float).copy()
        )
        self.mic_pbc = (
            None if mic_pbc is None
            else np.asarray(mic_pbc, dtype=bool).copy()
        )
        if self.force_mode not in ("auto", "finite_difference", "analytic"):
            raise ValueError(
                "force_mode must be 'auto', 'finite_difference', or "
                f"'analytic', got {force_mode!r}"
            )

    # --------- internal helpers --------- #

    def _apply_mask(self, flat_pos: np.ndarray) -> np.ndarray:
        if self.index_constraints is None:
            return flat_pos.reshape(1, -1)
        return flat_pos[np.ravel(self.index_constraints)].reshape(1, -1)

    def _to_gp_flat(self, flat_pos: np.ndarray) -> np.ndarray:
        positions = np.asarray(flat_pos, dtype=float).reshape(-1, 3)
        return _positions_to_gp_frame(
            positions,
            mic_reference_positions=self.mic_reference_positions,
            mic_cell=self.mic_cell,
            mic_pbc=self.mic_pbc,
        ).reshape(-1)

    def _predict(self, flat_pos: np.ndarray, want_unc: bool = False):
        xm = self._apply_mask(flat_pos)
        out = self.gp.predict(test_fp=xm, uncertainty=want_unc)
        e = float(out["prediction"][0][0]) + self.scaling_targets
        if want_unc:
            # 2-sigma uncertainty.
            return e, 2.0 * float(out["uncertainty_with_reg"][0])
        return e

    # --------- ASE Calculator hook --------- #

    def calculate(
        self,
        atoms=None,
        properties=("energy", "forces"),
        system_changes=all_changes,
    ):
        Calculator.calculate(self, atoms, properties, system_changes)
        raw_pos = self.atoms.get_positions().reshape(-1)
        pos = self._to_gp_flat(raw_pos)
        n = pos.size
        if self.index_constraints is None:
            active_idx = np.arange(n, dtype=int)
        else:
            active_idx = np.asarray(self.index_constraints).reshape(-1)
        n_free = int(active_idx.size)

        forces_flat = np.zeros(n, dtype=float)
        force_unc = None

        # ---- fast path: analytic gradient from RBFKernelGrad posterior ---- #
        if self.force_mode == "finite_difference":
            use_grad_backend = False
        elif self.force_mode == "analytic":
            use_grad_backend = bool(getattr(self.gp, "_use_grad_backend", False))
            if not use_grad_backend:
                raise RuntimeError(
                    "force_mode='analytic' requested but the GP gradient "
                    "backend is not active"
                )
        else:
            use_grad_backend = bool(getattr(self.gp, "_use_grad_backend", False))
        if use_grad_backend and n_free > 0:
            xm = self._apply_mask(pos)                              # (1, n_free)
            out = self.gp.predict(
                test_fp=xm, uncertainty=True, get_gradients=True,
            )
            e0 = float(out["prediction"][0][0]) + self.scaling_targets
            unc = 2.0 * float(out["uncertainty_with_reg"][0])
            grads_masked = np.asarray(out["gradient"]).reshape(-1)  # (n_free,)
            forces_flat[active_idx] = -grads_masked
            if "gradient_std" in out:
                force_unc = 2.0 * float(np.max(out["gradient_std"]))
        else:
            # ---- slow path: finite differences (value-only GP) ---- #
            e0, unc = self._predict(pos, want_unc=True)
            if n_free > 0:
                # test_point shape = (1, n_free), holding the values of the
                # free DOFs at the current position.
                pos_masked = pos[active_idx].reshape(1, -1)        # (1, n_free)

                # Batched perturbations: (n_free, n_free). For row i,
                # column i is the i-th free DOF perturbed by +h (resp. -h).
                h = self.finite_step
                geom_test_pos = np.tile(pos_masked, (n_free, 1))
                geom_test_neg = np.tile(pos_masked, (n_free, 1))
                diag_idx = np.arange(n_free)
                geom_test_pos[diag_idx, diag_idx] += h
                geom_test_neg[diag_idx, diag_idx] -= h

                # One batched GP call per direction.
                # ``uncertainty=False`` skips the variance solve on batched calls.
                f_pos = np.asarray(
                    self.gp.predict(
                        test_fp=geom_test_pos,
                        uncertainty=False,
                        energy_only=True,
                    )
                    ["prediction"]
                ).reshape(-1)
                f_neg = np.asarray(
                    self.gp.predict(
                        test_fp=geom_test_neg,
                        uncertainty=False,
                        energy_only=True,
                    )
                    ["prediction"]
                ).reshape(-1)

                # Central-difference gradient in masked space, then unmask.
                grads_masked = (f_pos - f_neg) / (2.0 * h)         # (n_free,)
                forces_flat[active_idx] = -grads_masked

        self.results["energy"] = e0
        self.results["forces"] = forces_flat.reshape(-1, 3)
        self.results["uncertainty"] = unc
        if force_unc is not None:
            self.results["force_uncertainty"] = force_unc
        if hasattr(self.atoms, "info"):
            self.atoms.info["uncertainty"] = unc


# --------------------------------------------------------------------------- #
# Delta-learning calculator wrapper                                            #
# --------------------------------------------------------------------------- #


class _DeltaASECalc(Calculator):
    """E_pred = E_MLP + δ_GP,  F_pred = F_MLP + δ_F_GP.

    The wrapped ``gp_calc`` was trained on residuals
      δ_E = E_DFT − E_MLP   and   δ_F = F_DFT − F_MLP.
    Uncertainty is taken from the GP only (MLP is deterministic).
    """

    implemented_properties = ["energy", "forces"]
    nolabel = True

    def __init__(self, gp_calc: "ASECalc", mlp_calc):
        super().__init__()
        self.gp_calc = gp_calc
        self.mlp_calc = mlp_calc

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        if properties is None:
            properties = self.implemented_properties
        super().calculate(atoms, properties, system_changes)

        gp_a = atoms.copy()
        gp_a.calc = self.gp_calc
        delta_e = gp_a.get_potential_energy()
        delta_f = gp_a.get_forces()
        unc = self.gp_calc.results.get("uncertainty", 0.0)
        force_unc = self.gp_calc.results.get("force_uncertainty", 0.0)

        mlp_a = atoms.copy()
        mlp_a.calc = self.mlp_calc
        e_mlp = mlp_a.get_potential_energy()
        f_mlp = mlp_a.get_forces()

        # Keep the baseline components alongside the combined prediction.
        # Path diagnostics run immediately after each NEB force evaluation and
        # can reuse these values instead of evaluating the same MACE structure
        # a second time.
        self.results = {
            "energy": float(e_mlp + delta_e),
            "forces": np.asarray(f_mlp + delta_f, dtype=float),
            "uncertainty": float(unc),
            "force_uncertainty": float(force_unc),
            "mlp_energy": float(e_mlp),
            "mlp_forces": np.asarray(f_mlp, dtype=float).copy(),
            "delta_energy": float(delta_e),
        }


# --------------------------------------------------------------------------- #
# MLNEB                                                                        #
# --------------------------------------------------------------------------- #


__version__ = "1.2.0-botorch"


# --------------------------------------------------------------------------- #
# CHGCAR wavefunction caching helpers                                          #
# --------------------------------------------------------------------------- #


def _compute_structure_distance(atoms1, atoms2) -> float:
    """RMS per-atom displacement between two Atoms objects."""
    assert len(atoms1) == len(atoms2), "atom count mismatch"
    return atoms_rmsd(atoms1, atoms2)


def _find_best_wavefunction(atoms, wf_dir: str, threshold: float):
    """Return (rms, subfolder) of closest cached structure, or (None, None)."""
    best_rms = float("inf")
    best_folder = None
    for name in os.listdir(wf_dir):
        sub = os.path.join(wf_dir, name)
        poscar = os.path.join(sub, "POSCAR")
        if os.path.isfile(poscar):
            try:
                ref = read(poscar)
                rms = _compute_structure_distance(atoms, ref)
                if rms < best_rms:
                    best_rms, best_folder = rms, sub
            except Exception:
                continue
    if best_rms <= threshold:
        return best_rms, best_folder
    return None, None


def _save_new_wavefunction(atoms, wf_dir: str) -> None:
    """Save current structure's POSCAR + CHGCAR into a new numbered subfolder."""
    existing = [
        d for d in os.listdir(wf_dir)
        if os.path.isdir(os.path.join(wf_dir, d)) and d.isdigit()
    ]
    nums = sorted(int(d) for d in existing) if existing else []
    next_num = nums[-1] + 1 if nums else 1
    sub = os.path.join(wf_dir, f"{next_num:02d}")
    os.makedirs(sub, exist_ok=True)
    write(os.path.join(sub, "POSCAR"), atoms, format="vasp")
    if os.path.exists("CHGCAR"):
        shutil.copy("CHGCAR", os.path.join(sub, "CHGCAR"))


class MLNEB:
    def __init__(
        self,
        start,
        end,
        prev_calculations=None,
        n_images: Union[int, float] = 0.25,
        k: Optional[float] = None,
        interpolation="linear",
        mic: bool = False,
        neb_method: str = "improvedtangent",
        ase_calc=None,
        restart: bool = True,
        force_consistent: Optional[bool] = None,
        use_chgcar: bool = True,
        wf_dir: str = "./saved_wavefunctions",
        wf_threshold: float = 0.8,
        training_set=None,
        mlp_calculator=None,
        mlp_initial: bool = False,
        delta: bool = False,
        fix_width: bool = False,
        gp_mode: str = "botorch",
        gp_lengthscale_bounds: Optional[tuple] = None,
        gp_max_cg_iterations: Optional[int] = 1000,
        gp_force_mode: str = "auto",
        gp_optimizer: str = "adam",
        gp_optimizer_max_iter: Optional[int] = 15000,
        active_set: Union[bool, int] = False,
        dynamic_initial_guess: bool = False,
        spring_mode: str = "uniform",
        k_max: Optional[float] = None,
    ):
        if ase_calc is None:
            raise ValueError('ASE calculator not provided (see "ase_calc" flag).')
        self.ase_calc = ase_calc
        self.use_chgcar = use_chgcar
        self.wf_dir = wf_dir
        self.wf_threshold = wf_threshold
        if use_chgcar:
            os.makedirs(wf_dir, exist_ok=True)
        self.fc = force_consistent
        self.neb_method = neb_method
        self.mic = mic
        self.n_images_req = n_images
        self.spring = k
        self.spring_mode = _normalize_spring_mode(spring_mode)
        self._spring_max_requested = k_max
        self.spring_max = None
        self.iter = 0
        self.feval = 0
        self.energy_forward = 0.0
        self.energy_backward = 0.0
        self.tab_neb = None
        self.max_abs_forces = 0.0
        self.s = None
        self.e = None
        self.sfit = None
        self.efit = None
        self.uncertainty_path = np.zeros(0)
        self.e_path = np.zeros(0)
        self.delta_residual_path = np.zeros(0)
        self.version = f"ML-NEB {__version__}"
        self.fix_width = bool(fix_width)
        self.gp_mode = str(gp_mode).lower().replace("-", "_")
        if self.gp_mode in ("fixed_width", "fix_width"):
            self.fix_width = True
            self.gp_mode = "single_width"
        if self.gp_mode in ("kinetsight_like", "legacy", "legacy_like"):
            self.gp_mode = "kinetsight"
        if self.gp_mode not in ("botorch", "single_width", "kinetsight"):
            raise ValueError(
                "gp_mode must be 'botorch', 'single_width', or "
                "'kinetsight', "
                f"got {gp_mode!r}"
            )
        self.gp_force_mode = str(gp_force_mode).lower().replace("-", "_")
        if self.gp_force_mode == "auto" and self.gp_mode == "kinetsight":
            self.gp_force_mode = "finite_difference"
        if self.gp_force_mode not in ("auto", "finite_difference", "analytic"):
            raise ValueError(
                "gp_force_mode must be 'auto', 'finite_difference', or "
                f"'analytic', got {gp_force_mode!r}"
            )
        self.gp_optimizer = str(gp_optimizer).lower().replace("-", "_")
        if self.gp_optimizer in ("l_bfgs", "l_bfgsb", "lbfgsb"):
            self.gp_optimizer = "lbfgs"
        if self.gp_optimizer in (
            "scipy_l_bfgs_b",
            "scipy_lbfgs_b",
            "scipy_lbfgsb",
        ):
            self.gp_optimizer = "scipy_lbfgsb"
        if self.gp_mode == "kinetsight" and self.gp_optimizer == "lbfgs":
            self.gp_optimizer = "scipy_lbfgsb"
        if self.gp_optimizer not in ("adam", "lbfgs", "scipy_lbfgsb"):
            raise ValueError(
                "gp_optimizer must be 'adam', 'lbfgs', or 'scipy_lbfgsb', "
                f"got {gp_optimizer!r}"
            )
        if (
            gp_optimizer_max_iter is not None
            and int(gp_optimizer_max_iter) <= 0
        ):
            raise ValueError(
                "gp_optimizer_max_iter must be a positive integer or None"
            )
        self.gp_optimizer_max_iter = (
            None
            if gp_optimizer_max_iter is None
            else int(gp_optimizer_max_iter)
        )
        self.gp_lengthscale_bounds = gp_lengthscale_bounds
        if (
            gp_max_cg_iterations is not None
            and int(gp_max_cg_iterations) <= 0
        ):
            raise ValueError(
                "gp_max_cg_iterations must be a positive integer or None"
            )
        self.gp_max_cg_iterations = (
            None
            if gp_max_cg_iterations is None
            else int(gp_max_cg_iterations)
        )
        if isinstance(active_set, bool):
            self.active_set = bool(active_set)
            self._active_set_requested_size = None
        else:
            active_size = int(active_set)
            self.active_set = active_size > 0
            self._active_set_requested_size = active_size if active_size > 0 else None
        self.active_reuse_rms = 0.03
        self._forced_active_indices = set()
        self._last_acquisition_reused = False
        self._last_acquired_index = None
        self._active_path_stable_count = 0
        self._active_path_last_barrier = None
        self._active_path_file = "active_path.traj"
        self.dynamic_initial_guess = bool(dynamic_initial_guess)
        self._dynamic_initial_guess_file = "dynamic_initial_guess.traj"
        self._dynamic_initial_guess_best_fmax = float("inf")
        self.adaptive_ml_budget = False
        self._adaptive_ml_budget_min_steps = 500
        self._adaptive_ml_budget_patience = 3
        self._adaptive_ml_budget_min_improvement = 0.02
        self.uncertainty_gated_ml_steps = False
        self.full_ml_uncertainty = None
        self.mid_ml_uncertainty = None
        self.mid_uncertainty_ml_steps = 300
        self.high_uncertainty_ml_steps = 120
        self._true_fmax_history: List[float] = []
        self._dft_time_ema = None

        # ---- normalise start / end endpoints ---- #
        if isinstance(start, Atoms):
            write("initial.traj", start)
            start = "initial.traj"
        if isinstance(end, Atoms):
            write("final.traj", end)
            end = "final.traj"
        if isinstance(prev_calculations, list):
            write("prev_calcs.traj", prev_calculations)
            prev_calculations = "prev_calcs.traj"
        if isinstance(training_set, list):
            write("training_set_input.traj", training_set)
            training_set = "training_set_input.traj"

        # ---- path initialization and delta-learning setup ---- #
        interpolation, self._user_path, self._mlp_init_calc, self.delta_calc = (
            _resolve_mlp_delta_config(
                interpolation=interpolation,
                mlp_calculator=mlp_calculator,
                mlp_initial=mlp_initial,
            )
        )
        self.delta = bool(delta)
        if self.delta and self.delta_calc is None:
            raise ValueError(
                "delta=True requires an MLP calculator. "
                "Pass mlp_calculator=<calc>."
            )

        self.start = start
        self.end = end
        self.interpolation = interpolation

        is_endpoint = _read_endpoint_images(start)
        fs_endpoint = _read_endpoint_images(end)

        # ---- build training set from endpoints or previous run ---- #
        eval_file = prev_calculations if prev_calculations is not None \
            else "training_set.traj"
        if restart and os.path.exists(eval_file):
            eval_atoms = read(eval_file, ":")
        else:
            eval_atoms = list(is_endpoint) + list(fs_endpoint)
            write("./training_set.traj", eval_atoms)

        # ---- merge extra training_set structures if provided ---- #
        if training_set is not None:
            extra_atoms = read(training_set, ":")
            eval_atoms = list(eval_atoms) + list(extra_atoms)
            write("./training_set.traj", eval_atoms)

        gp_mic_reference = _gp_mic_reference(self.mic, is_endpoint[-1])
        trj = ase_to_kinetsight(
            eval_atoms, mic_reference=gp_mic_reference
        )
        self.list_train = list(trj["list_train"])
        self.list_true_targets = list(trj["list_targets"])
        self.list_true_gradients = list(trj["list_gradients"])
        self.list_targets = list(self.list_true_targets)
        self.list_gradients = list(self.list_true_gradients)
        self.pool_atoms = [clone_atoms_with_results(atoms) for atoms in eval_atoms]
        self.constraints = trj["constraints"] if trj["constraints"] else None
        self.num_atoms = trj["num_atoms"]

        # delta-learning: replace DFT values with residuals δ = DFT − MLP
        if self.delta:
            for i, atoms in enumerate(eval_atoms):
                tmp = atoms.copy()
                tmp.calc = self.delta_calc
                e_mlp = tmp.get_potential_energy()
                f_mlp = tmp.get_forces()
                self.list_targets[i] = self.list_targets[i] - e_mlp
                self.list_gradients[i] = (
                    self.list_gradients[i] + f_mlp.reshape(-1)
                )

        self.ase_ini = clone_atoms_with_results(is_endpoint[-1])
        self.num_atoms = len(self.ase_ini)
        self.magmom_is = self.ase_ini.get_initial_magnetic_moments()
        self.magmom_fs = fs_endpoint[-1].get_initial_magnetic_moments()

        # Endpoint energies (used as the prior-shift target).
        self.initial_endpoint = is_endpoint[-1]
        self.final_endpoint = fs_endpoint[-1]
        (
            self.gp_mic_reference_positions,
            self.gp_mic_cell,
            self.gp_mic_pbc,
        ) = _mic_reference_data(gp_mic_reference)
        self.energy_is = self.list_targets[0]
        self.energy_fs = self.list_targets[-1]
        self.max_targets = float(np.max([self.energy_is, self.energy_fs]))

        # ---- constraint mask ---- #
        self.index_mask = free_dofs(eval_atoms[0]) if self.constraints else None

        # ---- decide n_images and spring constant ---- #
        is_pos = _flat_positions_for_gp(
            self.initial_endpoint,
            mic_reference_positions=self.gp_mic_reference_positions,
            mic_cell=self.gp_mic_cell,
            mic_pbc=self.gp_mic_pbc,
        )
        fs_pos = _flat_positions_for_gp(
            self.final_endpoint,
            mic_reference_positions=self.gp_mic_reference_positions,
            mic_cell=self.gp_mic_cell,
            mic_pbc=self.gp_mic_pbc,
        )
        self.d_start_end = float(np.linalg.norm(is_pos - fs_pos))
        if isinstance(self.n_images_req, float):
            n_img = max(3, int(self.d_start_end / self.n_images_req))
        else:
            n_img = int(self.n_images_req)
        self.n_images = n_img
        if self.spring is None:
            self.spring = float(np.sqrt((self.n_images - 1) / max(
                self.d_start_end, 1e-8
            )))
        if self._user_path is None:
            self._configure_spring_bounds()
        self._active_set_min_size = max(12, self.n_images + 2)
        self._active_set_max_size = 80
        if self._active_set_requested_size is None:
            self._active_set_target_size = max(
                24, min(self._active_set_max_size, 2 * self.n_images + 8)
            )
        else:
            self._active_set_target_size = max(
                self._active_set_min_size,
                min(self._active_set_max_size, self._active_set_requested_size),
            )

        # ---- build the initial interpolated path and cache it ---- #
        if self._user_path is not None:
            # User supplied a pre-computed path via interpolation="X.traj".
            user_imgs = read(self._user_path, ":")
            _is_pos = self.initial_endpoint.get_positions().flatten()
            _fs_pos = self.final_endpoint.get_positions().flatten()
            if not np.array_equal(user_imgs[0].get_positions().flatten(), _is_pos):
                user_imgs.insert(0, self.initial_endpoint.copy())
            if not np.array_equal(user_imgs[-1].get_positions().flatten(), _fs_pos):
                user_imgs.append(self.final_endpoint.copy())
            self.n_images = len(user_imgs)
            if k is None:
                self.spring = float(np.sqrt((self.n_images - 1) / max(
                    self.d_start_end, 1e-8
                )))
            self._configure_spring_bounds()
            self.images = user_imgs
        elif self._mlp_init_calc is not None:
            # User passed an ASE Calculator as interpolation → MLP pre-NEB.
            self.images = self._mlp_pre_neb()
        else:
            self.images = self._initial_interpolation()
        write(
            "path_history.traj",
            clone_path_with_true_endpoints(
                self.images, self.initial_endpoint, self.final_endpoint
            ),
        )

        self.path_distance = float(self.d_start_end)
        self.uncertainty_path = np.zeros(len(self.images))

        # ---- initialise per-image max forces from seed gradients ---- #
        self.list_max_abs_forces: List[float] = []
        for g in self._convergence_gradients():
            fmax = get_fmax(np.array([g]))
            self.max_abs_forces = float(np.max(np.abs(fmax)))
            self.list_max_abs_forces.append(self.max_abs_forces)
        if not self.list_max_abs_forces:
            self.max_abs_forces = 0.0

        self.gp: Optional[GaussianProcess] = None
        self.early_stoppers: List[EarlyStopper] = []
        self.fullout = False

        print_info_neb(self)

    # ------------------------------------------------------------------ #
    # GP training                                                         #
    # ------------------------------------------------------------------ #

    def _active_set_enabled(self) -> bool:
        return bool(getattr(self, "active_set", False))

    def _pool_rms_distance(self, x: np.ndarray, y: np.ndarray) -> float:
        diff = np.asarray(x, dtype=float).reshape(-1) - \
            np.asarray(y, dtype=float).reshape(-1)
        n_atoms = max(int(getattr(self, "num_atoms", 1)), 1)
        return float(np.linalg.norm(diff) / np.sqrt(n_atoms))

    def _path_gp_positions(self) -> List[np.ndarray]:
        path = []
        for img in getattr(self, "images", []) or []:
            path.append(
                _flat_positions_for_gp(
                    img,
                    mic_reference_positions=getattr(
                        self, "gp_mic_reference_positions", None
                    ),
                    mic_cell=getattr(self, "gp_mic_cell", None),
                    mic_pbc=getattr(self, "gp_mic_pbc", None),
                )
            )
        return path

    def _nearest_pool_index(self, flat_pos: np.ndarray) -> tuple[int, float]:
        train = getattr(self, "list_train", [])
        if not train:
            return -1, float("inf")
        distances = [
            self._pool_rms_distance(flat_pos, pool_pos)
            for pool_pos in train
        ]
        idx = int(np.argmin(distances))
        return idx, float(distances[idx])

    def _add_active_index(self, indices: list[int], idx: int, limit: int) -> None:
        if idx < 0 or idx in indices or len(indices) >= limit:
            return
        indices.append(idx)

    def _select_active_indices(self) -> np.ndarray:
        n_pool = len(self.list_targets)
        if not self._active_set_enabled() or n_pool == 0:
            self._active_indices = np.arange(n_pool, dtype=int)
            return self._active_indices

        limit = int(getattr(self, "_active_set_target_size", n_pool))
        limit = max(2, min(limit, n_pool))

        selected: list[int] = []
        for idx in (0, 1):
            if idx < n_pool:
                self._add_active_index(selected, idx, limit)

        for idx in sorted(getattr(self, "_forced_active_indices", set())):
            if idx < n_pool:
                self._add_active_index(selected, idx, limit)

        path_positions = self._path_gp_positions()
        for pos in path_positions:
            idx, _ = self._nearest_pool_index(pos)
            self._add_active_index(selected, idx, limit)

        if path_positions:
            peak_idx = len(path_positions) // 2
            if len(getattr(self, "e_path", [])) == len(path_positions):
                e_path = np.asarray(self.e_path, dtype=float)
                if e_path.size > 2:
                    peak_idx = int(np.argmax(e_path[1:-1]) + 1)
            for img_idx in range(max(0, peak_idx - 1),
                                 min(len(path_positions), peak_idx + 2)):
                idx, _ = self._nearest_pool_index(path_positions[img_idx])
                self._add_active_index(selected, idx, limit)

        recent_keep = 6
        for idx in range(max(0, n_pool - recent_keep), n_pool):
            self._add_active_index(selected, idx, limit)

        if len(selected) < limit:
            if path_positions:
                def path_dist(idx):
                    return min(
                        self._pool_rms_distance(self.list_train[idx], pos)
                        for pos in path_positions
                    )
            else:
                def path_dist(idx):
                    return 0.0

            ranked = sorted(
                range(n_pool),
                key=lambda idx: (
                    path_dist(idx),
                    -idx,
                ),
            )
            for idx in ranked:
                self._add_active_index(selected, idx, limit)
                if len(selected) >= limit:
                    break

        self._active_indices = np.asarray(sorted(selected), dtype=int)
        return self._active_indices

    def _training_view_for_gp(self):
        indices = self._select_active_indices()
        targets = np.asarray(self.list_targets, dtype=float)[indices]
        gradients = np.asarray(self.list_gradients, dtype=float)[indices]
        train = np.asarray(self.list_train, dtype=float)[indices]
        return indices, train, targets, gradients

    def _write_active_set_manifest(self, indices: np.ndarray) -> None:
        if not self._active_set_enabled():
            return
        if world is not None and getattr(world, "rank", 0) != 0:
            return
        data = {
            "iteration": int(getattr(self, "iter", 0)),
            "active_indices": [int(i) for i in np.asarray(indices).reshape(-1)],
            "pool_size": int(len(self.list_targets)),
            "target_size": int(getattr(self, "_active_set_target_size", 0)),
            "reuse_rms": float(getattr(self, "active_reuse_rms", 0.03)),
        }
        with open("active_set.json", "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)

    def _update_active_set_budget(self, timings: dict) -> None:
        if not self._active_set_enabled():
            return
        gp_time = float(timings.get("gp", 0.0) or 0.0)
        real_time = float(timings.get("real", 0.0) or 0.0)
        if gp_time <= 0.0 or real_time <= 0.0:
            return
        ema = getattr(self, "_dft_time_ema", None)
        self._dft_time_ema = real_time if ema is None else 0.7 * ema + 0.3 * real_time
        budget = 0.25 * float(self._dft_time_ema)
        current = int(getattr(self, "_active_set_target_size", len(self.list_targets)))
        min_size = int(getattr(self, "_active_set_min_size", 12))
        max_size = int(getattr(self, "_active_set_max_size", 80))
        new_size = current
        if gp_time > budget and current > min_size:
            ratio = max(budget / gp_time, 1e-6)
            new_size = max(min_size, int(np.floor(current * ratio ** (1.0 / 3.0))))
        elif gp_time < 0.5 * budget and current < max_size:
            new_size = min(max_size, current + 4)
        if new_size != current:
            parprint(
                f"[active-set] GP {gp_time:.2f}s vs budget {budget:.2f}s; "
                f"target size {current} -> {new_size}"
            )
            self._active_set_target_size = int(new_size)

    def _maybe_promote_active_path(self) -> None:
        if not self._active_set_enabled():
            return
        if int(getattr(self, "iter", 0)) < 5:
            return
        if self.uncertainty_path.size > 2:
            unc_max = float(np.max(self.uncertainty_path[1:-1]))
        else:
            unc_max = 0.0
        if unc_max > 0.10:
            self._active_path_stable_count = 0
            self._active_path_last_barrier = self.energy_forward
            return
        last_barrier = getattr(self, "_active_path_last_barrier", None)
        if last_barrier is not None and abs(self.energy_forward - last_barrier) < 0.03:
            self._active_path_stable_count += 1
        else:
            self._active_path_stable_count = 0
        self._active_path_last_barrier = self.energy_forward
        if self._active_path_stable_count >= 2:
            write(
                self._active_path_file,
                clone_path_with_true_endpoints(
                    self.images, self.initial_endpoint, self.final_endpoint
                ),
            )
            parprint(
                f"[active-set] promoted {self._active_path_file} "
                f"at iter {self.iter}"
            )
            self._active_path_stable_count = 0

    def _cycle_zero_initial_guess(self) -> List[Atoms]:
        """Return the first inner-cycle starting path.

        ``dynamic_initial_guess`` intentionally replaces only the original
        IDPP/initial path choice. It is updated from real DFT interior-point
        fmax values, not from surrogate forces.
        """
        if (
            bool(getattr(self, "dynamic_initial_guess", False))
            and os.path.exists(self._dynamic_initial_guess_file)
        ):
            if self.fullout:
                parprint("Using dynamic initial guess path.")
            return read(self._dynamic_initial_guess_file, ":")

        if self._active_set_enabled() and os.path.exists(self._active_path_file):
            if self.fullout:
                parprint("Using active path checkpoint.")
            return read(self._active_path_file, ":")

        if self.fullout:
            parprint("Using initial path.")
        return read("./path_history.traj", "0:" + str(self.n_images))

    def _maybe_update_dynamic_initial_guess(
        self, acquired_image_index: int, true_fmax: float
    ) -> bool:
        """Save the current predicted path when a real interior fmax improves.

        Endpoints are excluded because their DFT forces are already optimized
        and would otherwise dominate the best-fmax criterion.
        """
        if not bool(getattr(self, "dynamic_initial_guess", False)):
            return False
        if acquired_image_index <= 0 or acquired_image_index >= self.n_images - 1:
            return False
        true_fmax = float(true_fmax)
        if not np.isfinite(true_fmax):
            return False
        best = float(getattr(self, "_dynamic_initial_guess_best_fmax", float("inf")))
        if true_fmax >= best:
            return False

        write(
            self._dynamic_initial_guess_file,
            clone_path_with_true_endpoints(
                self.images, self.initial_endpoint, self.final_endpoint
            ),
        )
        self._dynamic_initial_guess_best_fmax = true_fmax
        if bool(getattr(self, "fullout", False)):
            parprint(
                "[dynamic-initial-guess] updated "
                f"{self._dynamic_initial_guess_file} from image "
                f"{acquired_image_index} with true fmax={true_fmax:.6f}"
            )
        return True

    def _ml_step_budget_for_uncertainty(
        self, unc_max: float, ml_steps: int
    ) -> tuple[int, bool, str]:
        """Choose the surrogate NEB budget from the current path uncertainty.

        The second return value tells the caller whether it is worth spending
        another surrogate cycle if this one exhausts its budget. High
        uncertainty means the model needs a new real-calculator point first.
        """
        base_steps = _normalize_positive_steps(ml_steps, "ml_steps")
        if not bool(getattr(self, "uncertainty_gated_ml_steps", False)):
            return base_steps, True, "uncertainty gate disabled"

        unc = float(unc_max)
        if not np.isfinite(unc):
            return (
                int(getattr(self, "high_uncertainty_ml_steps", 120)),
                False,
                "non-finite uncertainty",
            )

        full_threshold = getattr(self, "full_ml_uncertainty", None)
        if full_threshold is None:
            full_threshold = max(2.0 * float(self.unc_convergence), 0.08)
        full_threshold = float(full_threshold)

        mid_threshold = getattr(self, "mid_ml_uncertainty", None)
        if mid_threshold is None:
            mid_threshold = max(2.0 * full_threshold, full_threshold)
        mid_threshold = max(float(mid_threshold), full_threshold)

        mid_steps = min(
            base_steps,
            _normalize_positive_steps(
                getattr(self, "mid_uncertainty_ml_steps", 300),
                "mid_uncertainty_ml_steps",
            ),
        )
        high_steps = min(
            base_steps,
            _normalize_positive_steps(
                getattr(self, "high_uncertainty_ml_steps", 120),
                "high_uncertainty_ml_steps",
            ),
        )

        if unc <= full_threshold:
            return (
                base_steps,
                True,
                f"low uncertainty ({unc:.4f} <= {full_threshold:.4f})",
            )
        if unc <= mid_threshold:
            return (
                mid_steps,
                False,
                f"medium uncertainty ({unc:.4f} <= {mid_threshold:.4f})",
            )
        return (
            high_steps,
            False,
            f"high uncertainty ({unc:.4f} > {mid_threshold:.4f})",
        )

    def _adaptive_ml_budget_should_stop(
        self, n_steps_performed: int, ml_steps: int
    ):
        """Return whether a long surrogate run should hand control to DFT.

        This is deliberately conservative. It only activates after a sizeable
        surrogate optimisation and only when recent real-calculator fmax values
        have stopped improving. It does not claim convergence; it simply lets
        the current predicted path proceed to acquisition.
        """
        if not bool(getattr(self, "adaptive_ml_budget", False)):
            return False, ""

        min_steps = int(getattr(self, "_adaptive_ml_budget_min_steps", 500))
        if ml_steps <= min_steps or n_steps_performed < min_steps:
            return False, ""

        patience = int(getattr(self, "_adaptive_ml_budget_patience", 3))
        if patience <= 0:
            return False, ""

        raw_history = getattr(self, "_true_fmax_history", [])
        history = [float(x) for x in raw_history if np.isfinite(float(x))]
        if len(history) < patience + 2:
            return False, ""

        recent = history[-patience:]
        previous = history[:-patience]
        previous_best = min(previous)
        recent_best = min(recent)
        min_improvement = float(getattr(
            self, "_adaptive_ml_budget_min_improvement", 0.02
        ))
        if recent_best <= previous_best - min_improvement:
            return False, ""

        msg = (
            "adaptive ml budget stop after "
            f"{n_steps_performed} surrogate MDMin steps: true fmax stalled "
            f"(previous best={previous_best:.4f}, "
            f"recent best={recent_best:.4f})"
        )
        return True, msg

    def _train_gp(self) -> None:
        active_indices, train, targets, gradients = self._training_view_for_gp()

        self.max_target = float(np.max(targets))
        scaled_targets = targets - self.max_target
        sigma_f = 1e-3 + float(np.std(scaled_targets) ** 2)

        kinetsight_mode = self.gp_mode == "kinetsight"
        gp_path_distance = (
            float(self.d_start_end) if kinetsight_mode
            else float(self.path_distance)
        )

        width = gp_path_distance / 2.0
        if np.isnan(width) or width <= 0.05:
            width = gp_path_distance / 2.0
        width = max(float(width), 0.05)

        noise_energy = 0.005
        noise_forces = 0.0005

        signal_kernel = {
            "type": "gaussian",
            "width": width,
            "dimension": "single",
            "scaling": sigma_f,
        }
        noise_kernel = {
            # Noise multi-kernel with energy/force noise — absorbed
            # into the BoTorch likelihood.
            "type": "noise_multi",
            "hyperparameters": [noise_energy, noise_forces],
        }
        if kinetsight_mode:
            signal_kernel.update({
                "bounds": ((0.1, gp_path_distance),),
                "scaling_bounds": ((sigma_f, sigma_f),),
            })
            noise_kernel["bounds"] = ((0.001, 0.005), (0.0005, 0.002))
        kdict = [signal_kernel, noise_kernel]

        regularization = 0.0 if kinetsight_mode else noise_energy
        regularization_bounds = (
            (0.0, 0.0) if kinetsight_mode
            else (noise_energy, noise_energy)
        )
        lengthscale_bounds = self.gp_lengthscale_bounds
        if kinetsight_mode and lengthscale_bounds is None:
            lengthscale_bounds = (0.1, gp_path_distance)
        elif lengthscale_bounds == "auto":
            lengthscale_bounds = (0.1, max(float(self.path_distance), 0.1001))
        if lengthscale_bounds is None and self.gp_mode == "single_width":
            lengthscale_bounds = (0.1, max(float(self.path_distance), 0.1001))
        force_single_width = kinetsight_mode or self.gp_mode == "single_width"

        if self.index_mask is not None:
            train_m = train[:, self.index_mask]
            grads_m = gradients[:, self.index_mask]
        else:
            train_m = train
            grads_m = gradients

        parprint("\n")
        parprint("Training a Gaussian process...")
        if self._active_set_enabled():
            parprint(
                "Number of training points:",
                len(scaled_targets),
                f"(active set from pool of {len(self.list_targets)})",
            )
        else:
            parprint("Number of training points:", len(scaled_targets))
        self._write_active_set_manifest(active_indices)

        self.gp = GaussianProcess(
            train_fp=train_m,
            train_target=scaled_targets,
            gradients=grads_m,
            eval_gradients=True,            # ML-NEB requires forces
            kernel_list=kdict,
            regularization=regularization,
            regularization_bounds=regularization_bounds,
            optimize_hyperparameters=False,
            scale_data=False,
            fix_width=self.fix_width,
            single_width=force_single_width,
            lengthscale_bounds=lengthscale_bounds,
            max_cg_iterations=self.gp_max_cg_iterations,
            optimizer=self.gp_optimizer,
            optimizer_max_iter=self.gp_optimizer_max_iter,
        )
        self.gp.optimize_hyperparameters(global_opt=False)
        if self.fullout:
            parprint("Optimized hyperparameters:", self.gp.kernel_list)
        parprint("Gaussian process trained.")

    def _convergence_gradients(self) -> List[np.ndarray]:
        """Gradients used for physical convergence checks.

        In delta-learning mode ``list_gradients`` contains residual gradients
        for GP training. Physical convergence must still use true DFT forces.
        """
        true_gradients = getattr(self, "list_true_gradients", None)
        if true_gradients is not None:
            return true_gradients
        return self.list_gradients

    def _latest_convergence_gradient(self) -> np.ndarray:
        gradients = self._convergence_gradients()
        idx = getattr(self, "_last_acquired_index", None)
        if idx is not None and 0 <= int(idx) < len(gradients):
            return gradients[int(idx)]
        return gradients[-1]

    def _latest_train_gradient(self) -> np.ndarray:
        idx = getattr(self, "_last_acquired_index", None)
        if idx is not None and 0 <= int(idx) < len(self.list_gradients):
            return self.list_gradients[int(idx)]
        return self.list_gradients[-1]

    def _latest_train_target(self) -> float:
        idx = getattr(self, "_last_acquired_index", None)
        if idx is not None and 0 <= int(idx) < len(self.list_targets):
            return float(self.list_targets[int(idx)])
        return float(self.list_targets[-1])

    def _latest_true_target(self) -> float:
        true_targets = getattr(self, "list_true_targets", self.list_targets)
        idx = getattr(self, "_last_acquired_index", None)
        if idx is not None and 0 <= int(idx) < len(true_targets):
            return float(true_targets[int(idx)])
        return float(true_targets[-1])

    # ------------------------------------------------------------------ #
    # Path / image utilities                                              #
    # ------------------------------------------------------------------ #

    def _configure_spring_bounds(self) -> None:
        """Validate the selected spring mode and resolve its upper bound."""
        self.spring = float(self.spring)
        if not np.isfinite(self.spring) or self.spring <= 0.0:
            raise ValueError("k must be a positive finite number")
        if self.spring_mode == "energy_weighted":
            requested = self._spring_max_requested
            self.spring_max = (
                10.0 * self.spring if requested is None else float(requested)
            )
            # Reuse the pure formula helper for consistent bound validation.
            _energy_weighted_spring_constants(
                [0.0, 0.0], self.spring, self.spring_max
            )
        else:
            self.spring_max = self.spring

    def _build_relaxation_neb(
        self,
        images,
        *,
        climb: bool,
        allow_shared_calculator: bool = False,
    ):
        """Build a uniform or dynamically energy-weighted ASE NEB object."""
        spring_mode = _normalize_spring_mode(
            getattr(self, "spring_mode", "uniform")
        )
        kwargs = {
            "method": self.neb_method,
            "climb": bool(climb),
        }
        if allow_shared_calculator:
            kwargs["allow_shared_calculator"] = True
        if spring_mode == "energy_weighted":
            spring_max = getattr(self, "spring_max", None)
            if spring_max is None:
                spring_max = 10.0 * float(self.spring)
            return EnergyWeightedNEB(
                images,
                k=self.spring,
                k_max=spring_max,
                **kwargs,
            )
        return NEB(images, k=self.spring, **kwargs)

    def _create_ml_neb_images(
        self, images_interpolation: Optional[List[Atoms]],
    ) -> List[Atoms]:
        """Build a list of self.n_images ML-NEB images."""
        is_img = clone_endpoint_with_results(self.initial_endpoint)
        fs_img = clone_endpoint_with_results(self.final_endpoint)

        is_img.info["label"] = 0
        is_img.info["uncertainty"] = 0.0
        is_img.info["iteration"] = self.iter

        imgs = [is_img]
        for i in range(1, self.n_images - 1):
            image = self.initial_endpoint.copy()
            image.info["label"] = i
            image.info["uncertainty"] = 0.0
            image.info["iteration"] = self.iter
            image.calc = self._make_gp_calc()
            if images_interpolation is not None and \
                    len(images_interpolation) >= self.n_images:
                image.set_positions(
                    images_interpolation[i].get_positions()
                )
            if self.constraints is not None:
                image.set_constraint(self.constraints)
            imgs.append(image)

        fs_img.info["label"] = self.n_images - 1
        fs_img.info["uncertainty"] = 0.0
        fs_img.info["iteration"] = self.iter
        imgs.append(fs_img)

        # Endpoints need calculators for tangent/string evaluation. Prefer the
        # true endpoint single-point results; fall back to GP only for endpoint
        # files that genuinely lack calculator data.
        for ep in (imgs[0], imgs[-1]):
            if ep.calc is None:
                ep.calc = self._make_gp_calc()
            if self.constraints is not None:
                ep.set_constraint(self.constraints)
        return imgs

    def _initial_interpolation(self) -> List[Atoms]:
        """Build the very first interpolated path (no GP yet)."""
        is_img = self.initial_endpoint.copy()
        fs_img = self.final_endpoint.copy()
        imgs = [is_img]
        for _ in range(self.n_images - 2):
            imgs.append(is_img.copy())
        imgs.append(fs_img)
        neb = NEB(imgs, k=self.spring)
        try:
            neb.interpolate(
                method=self.interpolation, mic=self.mic, apply_constraint=True
            )
        except TypeError:
            neb.interpolate(method=self.interpolation)
        return imgs

    def _mlp_pre_neb(self, fmax: float = 0.1, steps: int = 200) -> List[Atoms]:
        """Run a cheap MLP NEB to obtain a physically reasonable initial path."""
        parprint("[ML-NEB] running MLP pre-NEB for initial path...")
        imgs = self._initial_interpolation()
        for img in imgs:
            img.calc = self._mlp_init_calc
            if self.constraints is not None:
                img.set_constraint(self.constraints)
        neb = self._build_relaxation_neb(
            imgs, climb=False, allow_shared_calculator=True
        )
        opt = MDMin(neb, dt=0.05, logfile=None)
        try:
            opt.run(fmax=fmax, steps=steps)
        except Exception as exc:
            parprint(f"[ML-NEB] MLP pre-NEB raised {exc!r}; using best-effort path")
        # Detach MLP calcs so GP calcs can be attached later.
        for img in imgs:
            img.calc = None
        return imgs

    def _make_gp_calc(self) -> Calculator:
        """Return an ASECalc (or _DeltaASECalc) for the current GP."""
        gp_calc = ASECalc(
            gp=self.gp, index_constraints=self.index_mask,
            scaling_targets=self.max_target,
            force_mode=self.gp_force_mode,
            mic_reference_positions=self.gp_mic_reference_positions,
            mic_cell=self.gp_mic_cell,
            mic_pbc=self.gp_mic_pbc,
        )
        if self.delta:
            return _DeltaASECalc(gp_calc, self.delta_calc)
        return gp_calc

    # ------------------------------------------------------------------ #
    # Path metrics                                                        #
    # ------------------------------------------------------------------ #

    def _get_results_predicted_path(self) -> None:

        try:
            try:
                from ase.utils.forcecurve import fit_images
                fit = fit_images(self.images)
                self.s = np.asarray(fit.path)
                self.e = np.asarray(fit.energies)
                self.sfit = np.asarray(fit.fit_path)
                self.efit = np.asarray(fit.fit_energies)
            except Exception:
                neb_tools = NEBTools(self.images)
                self.s, self.e, self.sfit, self.efit = neb_tools.get_fit()[0:4]
            self.path_distance = float(self.s[-1])
        except Exception:
            pass

        unc = []
        e = []
        delta_residual = []
        last_idx = len(self.images) - 1
        for idx, img in enumerate(self.images):
            try:
                energy = float(img.get_total_energy())
            except Exception:
                res = getattr(img.calc, "results", {}) or {}
                try:
                    energy = float(img.get_potential_energy())
                except Exception:
                    energy = float(res.get("energy", 0.0))
            e.append(energy)
            residual = 0.0
            if (
                idx != 0
                and idx != last_idx
                and getattr(self, "delta", False)
                and getattr(self, "delta_calc", None) is not None
            ):
                res = getattr(img.calc, "results", {}) or {}
                cached_total = res.get("energy")
                cached_delta = res.get("delta_energy")
                cached_mlp = res.get("mlp_energy")
                try:
                    cache_is_current = (
                        isinstance(img.calc, _DeltaASECalc)
                        and not img.calc.check_state(img)
                    )
                except Exception:
                    cache_is_current = False
                cache_matches = (
                    cache_is_current
                    and cached_total is not None
                    and cached_delta is not None
                    and cached_mlp is not None
                    and np.isclose(
                        float(cached_total), energy, rtol=0.0, atol=1e-12
                    )
                    and np.isclose(
                        float(cached_mlp) + float(cached_delta),
                        float(cached_total),
                        rtol=0.0,
                        atol=1e-12,
                    )
                )
                if cache_matches:
                    residual = abs(float(cached_delta))
                else:
                    # Backward-compatible fallback for user-supplied delta
                    # calculators that do not expose the cached components.
                    try:
                        tmp = img.copy()
                        tmp.calc = self.delta_calc
                        e_mlp = float(tmp.get_potential_energy())
                        residual = abs(energy - e_mlp)
                    except Exception:
                        residual = 0.0

            if idx == 0 or idx == last_idx:
                uncertainty = 0.0
            else:
                res = getattr(img.calc, "results", {}) or {}
                cached_uncertainty = res.get("uncertainty")
                cached_energy = res.get("energy")
                try:
                    if (
                        cached_uncertainty is not None
                        and cached_energy is not None
                        and np.isclose(float(cached_energy), energy)
                    ):
                        uncertainty = float(cached_uncertainty)
                    else:
                        flat_pos = _flat_positions_for_gp(
                            img,
                            mic_reference_positions=getattr(
                                self, "gp_mic_reference_positions", None
                            ),
                            mic_cell=getattr(self, "gp_mic_cell", None),
                            mic_pbc=getattr(self, "gp_mic_pbc", None),
                        )
                        if self.index_mask is not None:
                            flat_pos = flat_pos[self.index_mask]
                        pos_unc = flat_pos.reshape(1, -1)
                        u = self.gp.predict(test_fp=pos_unc, uncertainty=True)
                        uncertainty = 2.0 * float(u["uncertainty_with_reg"][0])
                except Exception:
                    uncertainty = float(res.get("uncertainty", 0.0))
            if hasattr(img, "info"):
                img.info["uncertainty"] = uncertainty
                img.info["delta_residual"] = residual
            unc.append(uncertainty)
            delta_residual.append(residual)
        self.uncertainty_path = np.asarray(unc)
        self.e_path = np.asarray(e)
        self.delta_residual_path = np.asarray(delta_residual)
        if hasattr(self, "e") and len(np.asarray(self.e)) == len(self.e_path):
            self.e = self.e_path.copy()

    def _build_state(self, n_step: Optional[int], opt_converged: bool,
                     emax_is_nan: bool) -> dict:
        """Assemble the state dict consumed by EarlyStopper hooks."""
        if self.uncertainty_path.size > 2:
            unc_max = float(np.max(self.uncertainty_path[1:-1]))
        else:
            unc_max = 0.0
        if self.e_path.size > 2:
            e_max = float(np.max(self.e_path[1:-1]))
        else:
            e_max = 0.0
        state = {
            "unc_path": self.uncertainty_path,
            "unc_path_max": unc_max,
            "e_path": self.e_path,
            "e_path_max": e_max,
            "e_path_min": float(np.min(self.e_path)) if self.e_path.size
            else 0.0,
            "max_target": self.max_target,
            "unc_convergence": getattr(self, "unc_convergence", 0.05),
            "iter": self.iter,
        }
        if n_step is not None:
            state["n_step"] = n_step
            state["opt_converged"] = bool(opt_converged)
            state["emax_is_nan"] = bool(emax_is_nan)
        return state

    # ------------------------------------------------------------------ #
    # Eval-and-append on the real calculator                              #
    # ------------------------------------------------------------------ #

    def _eval_and_append(self, interesting_point: np.ndarray) -> None:

        pos_ase = array_to_ase(interesting_point, self.num_atoms)
        self.ase_ini = self.initial_endpoint.copy()
        self.ase_ini.set_positions(pos_ase)
        if self.constraints is not None:
            self.ase_ini.set_constraint(self.constraints)

        fresh_calc = True  # whether we ran without a cached CHGCAR
        if self.use_chgcar:
            for fn in ("CHGCAR", "WAVECAR"):
                if os.path.exists(fn):
                    os.remove(fn)
            _, folder = _find_best_wavefunction(
                self.ase_ini, self.wf_dir, self.wf_threshold
            )
            if folder is not None:
                shutil.copy(os.path.join(folder, "CHGCAR"), "CHGCAR")
                self.ase_calc.set(icharg=1, lcharg=False)
                fresh_calc = False
                parprint(f"[CHGCAR] reusing wavefunction from {folder}")
            else:
                self.ase_calc.set(icharg=2, lcharg=True)
                parprint("[CHGCAR] no matching wavefunction found, running fresh SCF")

        if hasattr(self.ase_calc, "results"):
            self.ase_calc.results = {}
        self.ase_ini.calc = self.ase_calc
        e_true = _get_energy(self.ase_ini, self.fc)
        f_true = self.ase_ini.get_forces()

        if self.use_chgcar and fresh_calc and os.path.exists("CHGCAR"):
            _save_new_wavefunction(self.ase_ini, self.wf_dir)
            parprint(f"[CHGCAR] saved new wavefunction to {self.wf_dir}")

        e_train = e_true
        f_train = f_true
        if self.delta:
            tmp = self.ase_ini.copy()
            tmp.calc = self.delta_calc
            e_mlp = tmp.get_potential_energy()
            f_mlp = tmp.get_forces()
            e_train = e_true - e_mlp
            f_train = f_true - f_mlp

        self.list_train.append(
            _flat_positions_for_gp(
                self.ase_ini,
                mic_reference_positions=getattr(
                    self, "gp_mic_reference_positions", None
                ),
                mic_cell=getattr(self, "gp_mic_cell", None),
                mic_pbc=getattr(self, "gp_mic_pbc", None),
            )
        )
        self.list_targets.append(e_train)
        self.list_gradients.append(-f_train.reshape(-1))
        if not hasattr(self, "list_true_targets"):
            self.list_true_targets = []
        if not hasattr(self, "list_true_gradients"):
            self.list_true_gradients = []
        self.list_true_targets.append(e_true)
        self.list_true_gradients.append(-f_true.reshape(-1))
        if not hasattr(self, "pool_atoms"):
            self.pool_atoms = []
        self.pool_atoms.append(clone_atoms_with_results(self.ase_ini))
        self._last_acquired_index = len(self.list_targets) - 1
        self._last_acquisition_reused = False
        self.feval += 1

    def _matching_training_index(self, flat: np.ndarray):
        # Compare all coordinates in the GP frame, including restart samples.
        # The much larger repeat-guard RMSD is only for choosing alternatives.
        for idx, sample in enumerate(self.list_train):
            if np.max(np.abs(sample - flat)) <= 1e-8:
                return idx
        return None

    def _find_reusable_pool_index(self, interesting_point: np.ndarray):
        guard = getattr(self, "acquisition_repeat_guard", False)
        if not guard and not self._active_set_enabled():
            return None
        if len(getattr(self, "list_train", [])) == 0:
            return None
        flat = _positions_to_gp_frame(
            interesting_point,
            getattr(self, "gp_mic_reference_positions", None),
            getattr(self, "gp_mic_cell", None),
            getattr(self, "gp_mic_pbc", None),
        ).reshape(-1)
        if guard:
            match = self._matching_training_index(flat)
            if match is not None:
                return match, self._pool_rms_distance(flat, self.list_train[match])
        if not self._active_set_enabled():
            return None
        idx, dist = self._nearest_pool_index(flat)
        if idx < 0:
            return None
        tol = float(getattr(self, "active_reuse_rms", 0.03))
        if dist <= tol:
            return idx, dist
        return None

    def _acquire_point(self, interesting_point: np.ndarray) -> bool:
        reusable = self._find_reusable_pool_index(interesting_point)
        if reusable is not None:
            idx, dist = reusable
            atoms_pool = getattr(self, "pool_atoms", [])[idx]
            self.ase_ini = clone_atoms_with_results(atoms_pool)
            if self.constraints is not None:
                self.ase_ini.set_constraint(self.constraints)
            self._last_acquired_index = int(idx)
            self._last_acquisition_reused = True
            self._forced_active_indices.add(int(idx))
            parprint(
                f"[pool] candidate reused pool#{idx} "
                f"rms={dist:.5f} A; skipping real calculator"
            )
            return True

        _hb(self, f"BO iter {self.iter + 1}: REAL CALCULATOR (VASP) starting")
        self._eval_and_append(interesting_point)
        self._forced_active_indices.add(int(self._last_acquired_index))
        return False

    # ------------------------------------------------------------------ #
    # Acquisition                                                         #
    # ------------------------------------------------------------------ #

    def _pick_acquisition(self, acq: str,
                          stationary_point_found: bool) -> int:
        acq_kwargs = getattr(self, "_acq_kwargs", {})
        interior_idx, state = pick_acquisition(
            acq=acq,
            e_path=self.e_path,
            uncertainty_path=self.uncertainty_path,
            iter_idx=self.iter,
            unc_convergence=self.unc_convergence,
            stationary_point_found=stationary_point_found,
            n_train=len(self.list_targets),
            delta_residual_path=getattr(self, "delta_residual_path", None),
            **acq_kwargs,
        )
        # Persist sliding-window state for unc_adaptive_ucb.
        if state:
            self._acq_kwargs = {**acq_kwargs, **state}
        if self.acquisition_repeat_guard:
            original_idx = int(interior_idx)
            path = self._path_gp_positions()[1:-1]
            candidate_positions = path
            # Fixed slab atoms would artificially dilute a structural RMSD.
            # Compare only the unconstrained GP degrees of freedom when a
            # constraint mask is available.
            if self.index_mask is not None:
                active = np.asarray(self.index_mask, dtype=int)
                candidate_positions = [
                    position[active] for position in candidate_positions
                ]
            interior_idx, history, redirected = apply_repeat_guard(
                selected_idx=original_idx,
                uncertainty_path=self.uncertainty_path,
                candidate_positions=candidate_positions,
                recent_positions=self._acquisition_recent_positions,
                repeat_limit=self.acquisition_repeat_limit,
                rms_threshold=self.acquisition_repeat_rms_threshold,
            )
            if redirected:
                parprint(
                    "[acquisition-repeat-guard] redirected structurally "
                    f"repeated image {original_idx + 1} -> {interior_idx + 1}; "
                    "fallback=highest-uncertainty structurally novel image"
                )
            match = self._matching_training_index(path[interior_idx])
            if match is not None:
                uncertainty = np.asarray(self.uncertainty_path[1:-1])
                for alternative in np.argsort(-uncertainty, kind="stable"):
                    if self._matching_training_index(path[alternative]) is None:
                        parprint(f"[pool] image {interior_idx + 1} matches pool#{match}; "
                                 f"selecting unseen image {alternative + 1}")
                        interior_idx = int(alternative)
                        history[-1] = candidate_positions[interior_idx].copy()
                        break
            self._acquisition_recent_positions = history
        return interior_idx + 1  # +1 because interior is images[1:-1]

    # ------------------------------------------------------------------ #
    # The main BO loop                                                    #
    # ------------------------------------------------------------------ #

    def run(
        self,
        fmax: float = 0.05,
        unc_convergence: float = 0.05,
        steps: Optional[int] = None,
        trajectory: str = "ML_NEB_predicted.traj",
        acquisition: str = "uncertainty_then_ucb",
        acquisition_kwargs: Optional[dict] = None,
        acquisition_repeat_guard: bool = False,
        acquisition_repeat_limit: int = 3,
        acquisition_repeat_rms_threshold: float = 0.03,
        dt: float = 0.025,
        ml_steps: int = 750,
        max_step: float = 0.25,
        sequential: bool = False,
        full_output: bool = False,
        early_stoppers: Optional[Sequence[EarlyStopper]] = None,
        adaptive_ml_budget: bool = False,
        ml_cycles_limit: int = 2,
        uncertainty_gated_ml_steps: bool = False,
        full_ml_uncertainty: Optional[float] = None,
        mid_ml_uncertainty: Optional[float] = None,
        mid_uncertainty_ml_steps: int = 300,
        high_uncertainty_ml_steps: int = 120,
        diagnostics: bool = True,
    ) -> None:

        self.fmax = fmax
        self.unc_convergence = unc_convergence
        self.acquisition = acquisition
        self._acq_kwargs = dict(acquisition_kwargs) if acquisition_kwargs else {}
        self.acquisition_repeat_guard = bool(acquisition_repeat_guard)
        self.acquisition_repeat_limit = _normalize_positive_steps(
            acquisition_repeat_limit, "acquisition_repeat_limit"
        )
        self.acquisition_repeat_rms_threshold = float(
            acquisition_repeat_rms_threshold
        )
        if (
            not np.isfinite(self.acquisition_repeat_rms_threshold)
            or self.acquisition_repeat_rms_threshold <= 0.0
        ):
            raise ValueError(
                "acquisition_repeat_rms_threshold must be a positive "
                "finite number"
            )
        self._acquisition_recent_positions: list[np.ndarray] = []
        self.dt = dt
        self.ml_steps = ml_steps
        self.max_step = max_step
        self.fullout = bool(full_output)
        self.adaptive_ml_budget = bool(adaptive_ml_budget)
        self.ml_cycles_limit = _normalize_ml_cycles_limit(ml_cycles_limit)
        self.uncertainty_gated_ml_steps = bool(uncertainty_gated_ml_steps)
        self.full_ml_uncertainty = (
            None if full_ml_uncertainty is None
            else float(full_ml_uncertainty)
        )
        self.mid_ml_uncertainty = (
            None if mid_ml_uncertainty is None
            else float(mid_ml_uncertainty)
        )
        self.mid_uncertainty_ml_steps = _normalize_positive_steps(
            mid_uncertainty_ml_steps, "mid_uncertainty_ml_steps"
        )
        self.high_uncertainty_ml_steps = _normalize_positive_steps(
            high_uncertainty_ml_steps, "high_uncertainty_ml_steps"
        )
        self.diagnostics = bool(diagnostics)

        effective_full_unc = (
            self.full_ml_uncertainty
            if self.full_ml_uncertainty is not None
            else max(2.0 * float(unc_convergence), 0.08)
        )
        effective_mid_unc = (
            self.mid_ml_uncertainty
            if self.mid_ml_uncertainty is not None
            else max(2.0 * effective_full_unc, effective_full_unc)
        )

        # ---- choose early stoppers ---- #
        if early_stoppers is None:
            self.early_stoppers = [
                MaxUncertaintyStopper(max_step=max_step),
                EnergyAboveMaxStopper(margin=0.2),
            ]
        else:
            self.early_stoppers = list(early_stoppers)

        self._t_run_start = _time.perf_counter()

        # ---- diagnostic banner ---- #
        # Detect whether the gradient-augmented backend will engage. The
        # decision lives inside GaussianProcess._build_model (field
        # ``_use_grad_backend``): gradients must be present AND eval_gradients
        # must be True.
        gp_eval_grad_active = (
            len(self.list_gradients) > 0 and len(self.list_gradients[0]) > 0
        )
        if self.diagnostics:
            _print_run_config(
                self, fmax, unc_convergence, steps, ml_steps, dt, max_step,
                sequential, full_output, acquisition,
                self.acquisition_repeat_guard,
                self.acquisition_repeat_limit,
                self.acquisition_repeat_rms_threshold,
                self.early_stoppers, gp_eval_grad_active,
                self.adaptive_ml_budget, self.ml_cycles_limit,
                self.uncertainty_gated_ml_steps,
                effective_full_unc, effective_mid_unc,
                self.mid_uncertainty_ml_steps,
                self.high_uncertainty_ml_steps,
            )

        org_n_images = self.n_images
        if sequential:
            self.n_images = 3

        self.path_distance = float(self.d_start_end)

        # Start one third of the way from the higher-energy endpoint.
        if len(self.list_targets) == 2:
            part = 1 if self.energy_is >= self.energy_fs else 2
            index = min(self.n_images - 2, max(1, part * self.n_images // 3))
            interesting_point = self.images[index].positions.ravel().copy()
            if self.fullout:
                parprint("Performing initial third-point evaluation...")
            self._acquire_point(interesting_point)
            self.iter += 1
            self.max_forces = get_fmax(
                np.array([self._latest_convergence_gradient()])
            )
            self.max_abs_forces = float(np.max(np.abs(self.max_forces)))
            self.list_max_abs_forces.append(self.max_abs_forces)
            self._true_fmax_history.append(self.max_abs_forces)
            print_info_neb(self)
            store_trajectory_neb(self)

        stationary_point_found = False

        while True:
            # ----- per-iteration timing accumulator ----- #
            timings: dict = {}
            iter_t0 = _time.perf_counter()
            self._t_iter_start = iter_t0
            self._t_last_hb = iter_t0
            inner_stop_reason = "ok (MDMin converged)"
            mdmin_steps_total = 0
            ml_cycles_used = 0

            _hb(self, f"BO iter {self.iter + 1}: START "
                      f"(n_train={len(self.list_targets)})")

            # ===== step 1: train GP ===== #
            _hb(self, f"BO iter {self.iter + 1}: GP training started "
                      f"(n_train={len(self.list_targets)}, d_free="
                      f"{len(self.index_mask) if self.index_mask is not None else 3*self.num_atoms})")
            with _stopwatch(timings, "gp"):
                self._train_gp()
            _hb(self, f"BO iter {self.iter + 1}: GP training DONE")

            # ===== step 2: ML-NEB optimisation (bounded inner cycles) ===== #
            if self.fullout:
                parprint("Max number steps:", ml_steps)
            ml_cycles = 0

            with _stopwatch(timings, "inner"):
                while True:
                    if stationary_point_found:
                        self.n_images = org_n_images

                    if ml_cycles == 0:
                        starting_path = self._cycle_zero_initial_guess()
                    elif ml_cycles == 1:
                        if self.fullout:
                            parprint("Using last predicted path.")
                        starting_path = read(
                            "./path_history.traj",
                            str(-self.n_images) + ":",
                        )
                    else:
                        starting_path = self.images

                    _hb(self, f"BO iter {self.iter + 1}: inner cycle "
                              f"{ml_cycles}/{self.ml_cycles_limit} building NEB images "
                              f"(n_images={self.n_images})")

                    self.images = self._create_ml_neb_images(starting_path)

                    # Pre-optimisation: evaluate GP on initial path.
                    _hb(self, f"BO iter {self.iter + 1}: cycle {ml_cycles} "
                              f"computing initial-path GP energies+forces "
                              f"({self.n_images} images)")
                    for img in self.images:
                        img.get_potential_energy()
                    self._get_results_predicted_path()
                    if self.uncertainty_path.size > 2:
                        unc_max = float(np.max(self.uncertainty_path[1:-1]))
                    else:
                        unc_max = 0.0
                    _hb(self, f"BO iter {self.iter + 1}: cycle {ml_cycles} "
                              f"initial-path unc_max={unc_max:.4f} "
                              f"(threshold={self.max_step:.4f})")

                    cycle_ml_steps, allow_more_cycles, budget_reason = (
                        self._ml_step_budget_for_uncertainty(
                            unc_max=unc_max, ml_steps=ml_steps
                        )
                    )
                    if self.fullout:
                        parprint(
                            "[uncertainty-gated-ml] cycle "
                            f"{ml_cycles}: budget={cycle_ml_steps}, "
                            f"allow_more_cycles={allow_more_cycles}; "
                            f"{budget_reason}"
                        )

                    initial_state = self._build_state(
                        n_step=None, opt_converged=False, emax_is_nan=False,
                    )
                    initial_stop = False
                    for stopper in self.early_stoppers:
                        stop, msg = stopper.check_initial(initial_state)
                        if stop:
                            if self.fullout:
                                parprint(msg)
                            initial_stop = True
                            inner_stop_reason = (
                                f"early-stop on initial path: {msg}"
                            )
                            break

                    if initial_stop:
                        break

                    # ----- Inner MDMin loop with per-step early stop ----- #
                    ml_neb = self._build_relaxation_neb(
                        self.images, climb=True
                    )
                    if self.fullout:
                        parprint("Optimizing ML CI-NEB using dt:", dt)
                    neb_opt = MDMin(
                        ml_neb, dt=self.dt,
                        logfile=None if not self.fullout else "-",
                    )

                    ml_converged = False
                    n_steps_performed = 0
                    while not ml_converged:
                        prev_save_positions = [
                            img.get_positions().copy() for img in self.images
                        ]

                        _hb(self, f"BO iter {self.iter + 1} cycle {ml_cycles} "
                                  f"MDMin step {n_steps_performed + 1}/"
                                  f"{cycle_ml_steps} starting "
                                  f"(unc_max={unc_max:.4f})")

                        step_t0 = _time.perf_counter()
                        with _stopwatch(timings, "mdmin_step_total"):
                            neb_opt.run(fmax=fmax * 0.85, steps=1)
                        step_dt = _time.perf_counter() - step_t0
                        neb_opt.nsteps = 0
                        n_steps_performed += 1
                        mdmin_steps_total += 1

                        self._get_results_predicted_path()
                        if self.uncertainty_path.size > 2:
                            unc_max = float(np.max(self.uncertainty_path[1:-1]))
                        else:
                            unc_max = 0.0
                        if self.e_path.size > 2:
                            e_max = float(np.max(self.e_path[1:-1]))
                        else:
                            e_max = 0.0
                        _hb(self, f"BO iter {self.iter + 1} cycle {ml_cycles} "
                                  f"MDMin step {n_steps_performed} done "
                                  f"in {step_dt:.2f}s  "
                                  f"unc_max={unc_max:.4f} e_max={e_max:.4f} "
                                  f"max_target={self.max_target:.4f}")

                        # NaN fallback
                        emax_is_nan = bool(np.isnan(getattr(ml_neb, "emax", np.nan)))
                        if emax_is_nan:
                            if self.fullout:
                                parprint(
                                    "ml_neb.emax is NaN; reloading last "
                                    "persisted predicted path."
                                )
                            try:
                                atoms_list = read(
                                    "./path_history.traj",
                                    str(-self.n_images) + ":",
                                )
                                for j, src in enumerate(atoms_list):
                                    if j < len(self.images):
                                        self.images[j].positions = \
                                            src.get_positions()
                            except Exception:
                                pass
                            for img in self.images:
                                img.get_potential_energy()
                            self._get_results_predicted_path()
                            n_steps_performed = 10000
                            ml_converged = True
                            inner_stop_reason = "NaN emax fallback"
                            break

                        state = self._build_state(
                            n_step=n_steps_performed,
                            opt_converged=neb_opt.converged(),
                            emax_is_nan=False,
                        )

                        triggered = False
                        for stopper in self.early_stoppers:
                            stop, msg = stopper.check_step(state)
                            if stop:
                                if stopper.rollback_on_step:
                                    for j, img in enumerate(self.images):
                                        img.positions = prev_save_positions[j]
                                    for img in self.images:
                                        img.get_potential_energy()
                                    self._get_results_predicted_path()
                                if self.fullout:
                                    parprint(msg)
                                triggered = True
                                inner_stop_reason = (
                                    f"early-stop after step "
                                    f"{n_steps_performed}: {msg}"
                                )
                                break

                        if triggered:
                            ml_converged = True
                            break

                        stop_adaptive, adaptive_msg = (
                            self._adaptive_ml_budget_should_stop(
                                n_steps_performed=n_steps_performed,
                                ml_steps=cycle_ml_steps,
                            )
                        )
                        if stop_adaptive:
                            if self.fullout:
                                parprint(adaptive_msg)
                            ml_converged = True
                            inner_stop_reason = adaptive_msg
                            break

                        if neb_opt.converged():
                            ml_converged = True
                            inner_stop_reason = (
                                f"MDMin converged in {n_steps_performed} steps"
                            )
                            break

                        if n_steps_performed > cycle_ml_steps - 1:
                            if self.fullout:
                                parprint("Not converged yet...")
                            ml_converged = True
                            inner_stop_reason = (
                                f"hit ML step budget ({cycle_ml_steps}; "
                                f"{budget_reason})"
                            )
                            break

                    # If MDMin converged within budget, exit the cycle loop.
                    if n_steps_performed <= cycle_ml_steps - 1:
                        if self.fullout:
                            parprint("Converged opt. in the predicted landscape.")
                        ml_cycles_used = ml_cycles
                        break

                    if not allow_more_cycles:
                        inner_stop_reason = (
                            "uncertainty-gated budget exhausted; "
                            f"{budget_reason}"
                        )
                        ml_cycles_used = ml_cycles
                        break

                    ml_cycles += 1
                    ml_cycles_used = ml_cycles
                    if self.fullout:
                        parprint("ML cycles performed:", ml_cycles)
                    if ml_cycles >= self.ml_cycles_limit:
                        if self.fullout:
                            parprint("ML process not optimized...not safe...")
                            parprint("Change interpolation or numb. of images.")
                        inner_stop_reason = (
                            f"ml_cycles_limit exhausted "
                            f"({self.ml_cycles_limit} cycles; ML process not safe)"
                        )
                        break

            if mdmin_steps_total > 0 and "mdmin_step_total" in timings:
                timings["inner_avg"] = (
                    timings["mdmin_step_total"] / mdmin_steps_total
                )

            _hb(self, f"BO iter {self.iter + 1}: inner loop DONE "
                      f"(ml_cycles_used={ml_cycles_used}, "
                      f"mdmin_steps_total={mdmin_steps_total}, "
                      f"reason={inner_stop_reason})")

            # ===== step 3: refresh metrics + acquisition ===== #
            self._get_results_predicted_path()
            _hb(self, f"BO iter {self.iter + 1}: acquisition '"
                      f"{self.acquisition}' picking next image")
            with _stopwatch(timings, "acq"):
                next_idx = self._pick_acquisition(
                    self.acquisition, stationary_point_found,
                )
            interesting_point = (
                self.images[next_idx].get_positions().reshape(-1)
            )
            _hb(self, f"BO iter {self.iter + 1}: acquisition picked image "
                      f"{next_idx} (interior idx={next_idx - 1})")

            # ===== step 4: evaluate on real calculator (VASP / MACE / ...) ===== #
            if self.fullout:
                parprint("Performing evaluation on the real landscape...")
            _hb(self, f"BO iter {self.iter + 1}: checking pool for image {next_idx}")
            with _stopwatch(timings, "real"):
                reused_point = self._acquire_point(interesting_point)
            self.iter += 1
            true_fmax = float(np.max(np.abs(get_fmax(np.array([
                self._latest_convergence_gradient()
            ])))))
            eval_label = "POOL REUSE" if reused_point else "REAL CALCULATOR (VASP)"
            if self.delta:
                residual_fmax = float(np.max(np.abs(get_fmax(np.array([
                    self._latest_train_gradient()
                ])))))
                _hb(
                    self,
                    f"BO iter {self.iter}: {eval_label} DONE "
                    f"in {timings.get('real', 0):.2f}s "
                    f"(E_true={self._latest_true_target():.4f}, "
                    f"E_delta={self._latest_train_target():.4f}, "
                    f"fmax_true={true_fmax:.4f}, "
                    f"fmax_delta={residual_fmax:.4f})",
                )
            else:
                _hb(
                    self,
                    f"BO iter {self.iter}: {eval_label} DONE "
                    f"in {timings.get('real', 0):.2f}s "
                    f"(E={self._latest_train_target():.4f}, "
                    f"fmax={true_fmax:.4f})",
                )
            if self.fullout:
                parprint("Single-point calculation finished.")

            self._true_fmax_history.append(true_fmax)
            self._maybe_update_dynamic_initial_guess(next_idx, true_fmax)

            # ===== step 5: bookkeeping & print-outs ===== #
            parprint("\n")
            self.energy_forward = float(np.max(self.e_path) - self.e_path[0])
            self.energy_backward = float(np.max(self.e_path) - self.e_path[-1])
            self.max_forces = get_fmax(
                np.array([self._latest_convergence_gradient()])
            )
            self.max_abs_forces = float(np.max(np.abs(self.max_forces)))

            with _stopwatch(timings, "io"):
                print_info_neb(self)
                store_trajectory_neb(self)
                self._maybe_promote_active_path()
                self._update_active_set_budget(timings)

            # ----- per-iteration diagnostics ----- #
            timings["total"] = _time.perf_counter() - iter_t0
            if self.diagnostics:
                gp_kernel_list = (
                    self.gp.kernel_list if self.gp is not None else []
                )
                _print_iter_diagnostics(
                    self, iter_idx=self.iter, n_train=len(self.list_targets),
                    timings=timings, gp_kernel_list=gp_kernel_list,
                    ml_cycles_used=ml_cycles_used,
                    mdmin_steps=mdmin_steps_total,
                    inner_stop_reason=inner_stop_reason,
                    picked_idx=next_idx,
                )

            # ===== step 6: convergence ===== #
            if self.max_abs_forces <= fmax:
                stationary_point_found = True

            if (
                self.max_abs_forces <= fmax
                and self.n_images == org_n_images
            ):
                msg = "Congratulations! Stationary point is found! "
                msg += "Check the file 'training_set.traj' using ASE."
                parprint(msg)

                if (self.uncertainty_path.size > 2
                        and np.max(self.uncertainty_path[1:-1])
                        < unc_convergence):
                    # Retrain GP on the full data, refresh metrics, write final outputs.
                    self._train_gp()
                    self._get_results_predicted_path()
                    parprint(
                        "Congratulations! Your ML NEB is converged. "
                        "Use 'path_history.csv' and 'path_history.traj' "
                        "to inspect the predicted paths."
                    )
                    write(
                        trajectory,
                        clone_path_with_true_endpoints(
                            self.images,
                            self.initial_endpoint,
                            self.final_endpoint,
                        ),
                    )
                    parprint(
                        "The optimized predicted path can be found in:",
                        trajectory,
                    )
                    parprint(
                        "Number of steps performed in total:",
                        len(self.list_targets) - 2,
                    )
                    return

            if (reused_point and self.acquisition_repeat_guard
                    and not self._active_set_enabled()
                    and self.n_images == org_n_images):
                parprint("All interior images already sampled. Not converged.")
                break

            if steps is not None and steps <= self.iter:
                parprint("Maximum number iterations reached. Not converged.")
                break

        parprint(
            "Number of steps performed in total:",
            len(self.list_targets) - 2,
        )


__all__ = [
    "MLNEB",
    "ASECalc",
    "ase_to_kinetsight",
    "array_to_ase",
    "get_fmax",
    "print_info_neb",
    "store_trajectory_neb",
    "EarlyStopper",
    "MaxUncertaintyStopper",
    "EnergyAboveMaxStopper",
]
