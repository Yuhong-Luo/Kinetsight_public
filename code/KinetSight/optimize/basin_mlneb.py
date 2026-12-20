"""
Basin-based ML-NEB with three GPs (GP_R / GP_P / GP_TS).

Algorithm
---------
1. MLP pre-NEB on the initial linear/idpp interpolation gives a rough path.
2. Each interior image is relaxed downhill under the MLP calculator and
   labelled `R`, `P`, or `TS` by RMSD to the two endpoints.
3. A TS sub-band is extracted: consecutive non-basin images plus padding
   on each side. The two padding images become the sub-band boundary.
4. Three GPs are trained:
       GP_R  : R endpoint + R-side training points
       GP_P  : P endpoint + P-side training points
       GP_TS : TS-region training points (the active-learning workhorse)
5. Active learning loop on the sub-band only:
       - split mode: R/P labels -> basin GP, TS -> GP_TS
       - global_delta mode: every image -> one MACE + global delta GP
       - MDMin the sub-band
       - max-uncertainty acquisition on the GP_TS interior
       - true-eval the picked point, route to the matching GP, retrain
       - GP_R / GP_P are lazy: only retrained when triggered
6. Validation: the converged TS image is evaluated with the true calculator;
   if fmax > tolerance and ``fallback_to_full_band`` is True, we fall back to
   a full MLNEB run.

Public class: :class:`BasinBasedMLNEB`.
"""
from __future__ import annotations

import copy
import os
import shutil
from typing import List, Optional, Tuple

import numpy as np
from ase import Atoms
from ase.io import read, write
from ase.optimize import MDMin, BFGS

try:
    from ase.mep import NEB
except ImportError:  # pragma: no cover
    from ase.neb import NEB

try:
    from ase.parallel import parprint
except ImportError:  # pragma: no cover
    def parprint(*a, **kw):
        print(*a, **kw)

from ..regression import GaussianProcess
from .mlneb import (
    ASECalc, _DeltaASECalc, MLNEB, _get_energy, get_fmax, ase_to_kinetsight,
    _find_best_wavefunction, _save_new_wavefunction,
)
from .gp_coordinates import atoms_rmsd, free_dofs, max_force_norm, positions_rmsd


# --------------------------------------------------------------------------- #
# Internal constants (intentionally not exposed)                              #
# --------------------------------------------------------------------------- #

_ACQ_ALPHA = 1.0            # μ weight in acquisition
_ACQ_BETA = 0.3             # σ weight
_ACQ_GAMMA = 0.2            # fmax weight
_ACQ_NOVELTY = 0.2          # descriptor-novelty weight
_STABILITY_PATIENCE = 3     # # of stable iters before declaring converged
_SUBBAND_PADDING = 2        # # of basin-labelled images on each side
_BASIN_RETRAIN_DRIFT = 0.5  # multiplier of basin_rmsd_tol for retrain trigger
_DEFAULT_ACTIVE_POINTS = 30
_MLP_RELAX_STEPS = 100      # max steps for downhill basin labelling
_MLP_RELAX_FMAX = 0.05


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #


def _rmsd(atoms_a: Atoms, atoms_b: Atoms) -> float:
    """Per-atom RMS displacement between two structures."""
    return atoms_rmsd(atoms_a, atoms_b)


def _mlp_relax(atoms: Atoms, mlp_calc, steps: int = _MLP_RELAX_STEPS,
               fmax: float = _MLP_RELAX_FMAX) -> Atoms:
    """Minimise ``atoms`` under ``mlp_calc`` for at most ``steps`` BFGS iters."""
    work = atoms.copy()
    work.calc = mlp_calc
    opt = BFGS(work, logfile=None)
    try:
        opt.run(fmax=fmax, steps=steps)
    except Exception as exc:
        parprint(f"[basin] MLP relax failed: {exc!r}; keeping initial geometry")
    return work


def _label_image(relaxed: Atoms, r_end: Atoms, p_end: Atoms,
                 basin_rmsd_tol: float) -> str:
    """Return 'R', 'P', or 'TS' based on RMSD to each endpoint."""
    dR = _rmsd(relaxed, r_end)
    dP = _rmsd(relaxed, p_end)
    if dR < basin_rmsd_tol and dR <= dP:
        return "R"
    if dP < basin_rmsd_tol and dP < dR:
        return "P"
    return "TS"


def _extract_subband(labels: List[str], padding: int) -> Tuple[int, int]:
    """Return (lo, hi) image indices covering the TS region + padding.

    The returned range is inclusive on both ends and clamped to the path.
    If no TS-labelled image exists, fall back to the path interior.
    """
    n = len(labels)
    ts_idx = [i for i, lab in enumerate(labels) if lab == "TS"]
    if not ts_idx:
        return 1, n - 2
    lo = max(0, min(ts_idx) - padding)
    hi = min(n - 1, max(ts_idx) + padding)
    if lo == 0:
        lo = 1            # never absorb the true R endpoint
    if hi == n - 1:
        hi = n - 2        # never absorb the true P endpoint
    return lo, hi


def _position_rmsd_flat(pos_a, pos_b) -> float:
    """RMS displacement between two position arrays; ``inf`` if incompatible."""
    a = np.asarray(pos_a, dtype=float).reshape(-1, 3)
    b = np.asarray(pos_b, dtype=float).reshape(-1, 3)
    if a.shape != b.shape:
        return float("inf")
    return positions_rmsd(a, b)


def _descriptor_distance(desc_a, desc_b) -> float:
    """Euclidean distance between descriptor vectors, padding if needed."""
    a = np.asarray(desc_a, dtype=float).reshape(-1)
    b = np.asarray(desc_b, dtype=float).reshape(-1)
    if a.size != b.size:
        n = max(a.size, b.size)
        a = np.pad(a, (0, n - a.size))
        b = np.pad(b, (0, n - b.size))
    return float(np.linalg.norm(a - b))


def _rdf_signature(
    atoms: Atoms,
    active_indices=None,
    bins: int = 12,
    cutoff: float = 5.0,
) -> np.ndarray:
    """Low-dimensional local environment signature around active atoms.

    This is intentionally separate from the GP coordinate space: it guides
    acquisition/drop decisions without adding force-gradient dimensions. The
    descriptor is a species-resolved distance histogram from active atoms to
    all neighbours within ``cutoff``.
    """
    positions = np.asarray(atoms.get_positions(), dtype=float)
    numbers = np.asarray(atoms.get_atomic_numbers(), dtype=int)
    n_atoms = len(numbers)
    if n_atoms == 0:
        return np.zeros(int(max(bins, 1)), dtype=float)

    bins = int(max(bins, 1))
    cutoff = float(max(cutoff, 1e-8))
    if active_indices is None:
        active = np.arange(n_atoms, dtype=int)
    else:
        active = np.asarray(active_indices, dtype=int).reshape(-1)
        active = active[(active >= 0) & (active < n_atoms)]
        if active.size == 0:
            active = np.arange(n_atoms, dtype=int)

    species = np.unique(numbers)
    hist = np.zeros((len(species), bins), dtype=float)
    species_to_row = {int(z): i for i, z in enumerate(species)}
    for i in active:
        delta = positions - positions[int(i)]
        dist = np.linalg.norm(delta, axis=1)
        for j, r in enumerate(dist):
            if j == int(i) or r <= 1e-12 or r > cutoff:
                continue
            row = species_to_row[int(numbers[j])]
            col = min(int((r / cutoff) * bins), bins - 1)
            hist[row, col] += 1.0
    flat = hist.reshape(-1)
    norm = float(np.linalg.norm(flat))
    if norm > 1e-12:
        flat = flat / norm
    return flat


def _atom_indices_from_mask(index_mask, n_atoms: int):
    """Convert a coordinate mask to atom indices for descriptor focus."""
    if index_mask is None:
        return None
    coords = np.asarray(index_mask, dtype=int).reshape(-1)
    atoms = np.unique(coords // 3)
    atoms = atoms[(atoms >= 0) & (atoms < int(n_atoms))]
    return atoms if atoms.size else None


# --------------------------------------------------------------------------- #
# Lightweight GP container with lazy-retrain bookkeeping                       #
# --------------------------------------------------------------------------- #


class _BasinGP:
    """One Gaussian process, plus the data needed to decide whether to retrain.

    Holds raw position / energy / gradient lists (mirroring the layout used
    by :class:`MLNEB`) and the path-distance-derived kernel width.
    """

    def __init__(self, name: str, index_mask, delta_calc=None):
        self.name = name
        self.index_mask = index_mask
        self.delta_calc = delta_calc      # MLP baseline for delta learning
        self.list_train: List[np.ndarray] = []
        self.list_targets: List[float] = []
        self.list_gradients: List[np.ndarray] = []
        self.gp: Optional[GaussianProcess] = None
        self.max_target: float = 0.0
        self.kernel_width: float = 1.0
        self._dirty = True

    # --- data management --- #
    def add(self, pos: np.ndarray, energy: float, gradient: np.ndarray) -> None:
        self.list_train.append(np.asarray(pos).reshape(-1))
        self.list_targets.append(float(energy))
        self.list_gradients.append(np.asarray(gradient).reshape(-1))
        self._dirty = True

    def add_with_delta(self, atoms: Atoms, energy: float,
                       forces: np.ndarray) -> None:
        """Add a true-eval point using delta learning (stores δ_E, δ_F)."""
        assert self.delta_calc is not None, "delta_calc not set on this GP"
        tmp = atoms.copy()
        tmp.calc = self.delta_calc
        e_mlp = tmp.get_potential_energy()
        f_mlp = tmp.get_forces()
        pos = atoms.get_positions().reshape(-1)
        delta_e = energy - e_mlp
        delta_grad = -(forces - f_mlp).reshape(-1)   # stored as ∂δE/∂x
        self.add(pos, delta_e, delta_grad)

    def n_train(self) -> int:
        return len(self.list_targets)

    def mark_dirty(self) -> None:
        self._dirty = True

    @property
    def dirty(self) -> bool:
        return self._dirty

    # --- training --- #
    def train(self, kernel_width: float) -> None:
        if self.n_train() == 0:
            return
        targets = np.asarray(self.list_targets, dtype=float)
        gradients = np.asarray(self.list_gradients, dtype=float)
        train = np.asarray(self.list_train, dtype=float)
        self.max_target = float(np.max(targets))
        self.kernel_width = float(max(kernel_width, 0.05))
        scaled = targets - self.max_target
        sigma_f = 1e-3 + float(np.std(scaled) ** 2)
        kdict = [
            {"type": "gaussian", "width": self.kernel_width,
             "dimension": "single", "scaling": sigma_f},
            {"type": "noise_multi", "hyperparameters": [0.005, 0.0005]},
        ]
        if self.index_mask is not None:
            tm = train[:, self.index_mask]
            gm = gradients[:, self.index_mask]
        else:
            tm, gm = train, gradients
        self.gp = GaussianProcess(
            train_fp=tm, train_target=scaled, gradients=gm,
            eval_gradients=True, kernel_list=kdict,
            regularization=0.005, regularization_bounds=(0.005, 0.005),
            optimize_hyperparameters=False, scale_data=False,
        )
        self.gp.optimize_hyperparameters(global_opt=False)
        self._dirty = False
        parprint(f"[basin] trained GP_{self.name} "
                 f"(n={self.n_train()}, width={self.kernel_width:.3f})")

    def make_ase_calc(self):
        assert self.gp is not None, f"GP_{self.name} not trained yet"
        gp_calc = ASECalc(
            gp=self.gp, index_constraints=self.index_mask,
            scaling_targets=self.max_target,
        )
        if self.delta_calc is not None:
            return _DeltaASECalc(gp_calc, self.delta_calc)
        return gp_calc


# --------------------------------------------------------------------------- #
# Main class                                                                  #
# --------------------------------------------------------------------------- #


class BasinBasedMLNEB:
    """Basin-decomposed ML-NEB with three lazy GPs.

    Parameters
    ----------
    start, end
        Reactant / product structures. Either ASE ``Atoms`` or trajectory paths.
    mlp_calculator
        Fast surrogate (e.g. MACE) used for pre-NEB and basin labelling.
        Need not be persisted between calls.
    true_calculator
        Reference calculator (e.g. VASP) used for ground-truth evaluations.
    basin_rmsd_tol
        RMSD threshold (Å) for labelling an MLP-relaxed image as belonging
        to the R or P basin.
    ts_initial_radius
        Initial maximum displacement of TS-region images from the path tangent
        before a shrink is triggered. ``None`` selects ``2 * basin_rmsd_tol``.
    ts_min_radius
        Lower bound for ``ts_initial_radius`` after shrinks. Below this we
        either expand the sub-band or fall back.
    ts_shrink_factor
        Multiplicative shrink applied when uncertainty stays high.
    ts_uncertainty_tol
        2-σ uncertainty threshold for sub-band convergence. ``None`` picks a
        value scaled to the energy span seen so far.
    max_subband_expansions
        Hard limit on how often the sub-band is widened.
    ts_validation_fmax
        Maximum force tolerated at the converged TS image when true-eval'd.
    fallback_to_full_band
        If True, falls back to :class:`MLNEB` when validation fails.
    n_images
        Total images on the full path (same semantics as :class:`MLNEB`).
    interpolation, mic, neb_method, k
        Forwarded to the initial linear/IDPP interpolation.
    force_consistent
        Forwarded to ``get_potential_energy`` where supported.
    use_chgcar, wf_dir, wf_threshold
        Enable MLNEB-style CHGCAR reuse for true-calculator evaluations.
    """

    def __init__(
        self,
        start,
        end,
        mlp_calculator,
        true_calculator,
        basin_rmsd_tol: float = 0.25,
        ts_initial_radius: Optional[float] = None,
        ts_min_radius: float = 0.15,
        ts_shrink_factor: float = 0.7,
        ts_uncertainty_tol: Optional[float] = None,
        max_subband_expansions: int = 3,
        ts_validation_fmax: float = 0.05,
        fallback_to_full_band: bool = True,
        n_images: float = 0.25,
        interpolation: str = "linear",
        mic: bool = False,
        neb_method: str = "improvedtangent",
        k: Optional[float] = None,
        force_consistent: Optional[bool] = None,
        delta_learning: bool = False,
        use_chgcar: bool = True,
        wf_dir: str = "./saved_wavefunctions",
        wf_threshold: float = 0.8,
        descriptor_bins: int = 12,
        descriptor_cutoff: float = 5.0,
        novelty_rmsd_tol: float = 0.08,
        novelty_descriptor_tol: float = 0.08,
        model_strategy: str = "split",
        trust_region_chunk_steps: int = 10,
    ):
        if mlp_calculator is None or true_calculator is None:
            raise ValueError("Both mlp_calculator and true_calculator are required.")
        self.model_strategy = str(model_strategy).lower()
        if self.model_strategy not in {"split", "global_delta"}:
            raise ValueError("model_strategy must be 'split' or 'global_delta'.")
        if self.model_strategy == "global_delta" and not delta_learning:
            raise ValueError("model_strategy='global_delta' requires delta_learning=True.")
        self.mlp_calc = mlp_calculator
        self.true_calc = true_calculator
        self.use_chgcar = bool(use_chgcar)
        self.wf_dir = wf_dir
        self.wf_threshold = float(wf_threshold)
        if self.use_chgcar:
            os.makedirs(self.wf_dir, exist_ok=True)

        # Public knobs.
        self.basin_rmsd_tol = float(basin_rmsd_tol)
        self.ts_initial_radius = (
            float(ts_initial_radius) if ts_initial_radius is not None
            else 2.0 * self.basin_rmsd_tol
        )
        self.ts_min_radius = float(ts_min_radius)
        self.ts_shrink_factor = float(ts_shrink_factor)
        self.ts_uncertainty_tol = (
            float(ts_uncertainty_tol) if ts_uncertainty_tol is not None else None
        )
        self.max_subband_expansions = int(max_subband_expansions)
        self.ts_validation_fmax = float(ts_validation_fmax)
        self.fallback_to_full_band = bool(fallback_to_full_band)
        self.descriptor_bins = int(max(descriptor_bins, 1))
        self.descriptor_cutoff = float(max(descriptor_cutoff, 1e-8))
        self.novelty_rmsd_tol = float(max(novelty_rmsd_tol, 0.0))
        self.novelty_descriptor_tol = float(max(novelty_descriptor_tol, 0.0))
        self.trust_region_chunk_steps = int(max(trust_region_chunk_steps, 1))

        # Forwarded MLNEB knobs.
        self.n_images_req = n_images
        self.interpolation = interpolation
        self.mic = mic
        self.neb_method = neb_method
        self.k = k
        self.fc = force_consistent

        # ---- normalise endpoints ---- #
        if isinstance(start, Atoms):
            write("initial.traj", start)
            start = "initial.traj"
        if isinstance(end, Atoms):
            write("final.traj", end)
            end = "final.traj"
        self.start = start
        self.end = end

        self.initial_endpoint = read(start, "-1:")[-1]
        self.final_endpoint = read(end, "-1:")[-1]
        self.num_atoms = len(self.initial_endpoint)

        # ---- constraints (taken from start) ---- #
        cons = list(self.initial_endpoint.constraints) \
            if self.initial_endpoint.constraints else []
        self.constraints = cons if cons else None
        self.index_mask = free_dofs(self.initial_endpoint) if self.constraints else None
        self.descriptor_active_indices = _atom_indices_from_mask(
            self.index_mask, self.num_atoms,
        )

        # ---- path geometry / spring ---- #
        is_pos = self.initial_endpoint.get_positions().reshape(-1)
        fs_pos = self.final_endpoint.get_positions().reshape(-1)
        self.d_start_end = float(np.linalg.norm(is_pos - fs_pos))
        if isinstance(self.n_images_req, float):
            self.n_images = max(5, int(self.d_start_end / self.n_images_req))
        else:
            self.n_images = int(self.n_images_req)
        if self.k is None:
            self.spring = float(np.sqrt(
                (self.n_images - 1) / max(self.d_start_end, 1e-8)
            ))
        else:
            self.spring = float(self.k)

        # ---- delta-learning flag ---- #
        self.delta_learning = bool(delta_learning)
        _delta = self.mlp_calc if self.delta_learning else None

        # ---- training-set storage (used to seed the three GPs) ---- #
        self.gp_r = _BasinGP("R", self.index_mask, delta_calc=_delta)
        self.gp_p = _BasinGP("P", self.index_mask, delta_calc=_delta)
        self.gp_ts = _BasinGP("TS", self.index_mask, delta_calc=_delta)
        self.gp_global = (
            _BasinGP("GLOBAL", self.index_mask, delta_calc=_delta)
            if self.model_strategy == "global_delta"
            else None
        )

        self.path_distance = self.d_start_end
        self.iter = 0
        self.feval = 0
        self.images: List[Atoms] = []
        self.labels: List[str] = []
        self.subband_lo = 1
        self.subband_hi = self.n_images - 2
        self._last_basin_retrain_pos = {"R": None, "P": None}
        self._accepted_ts_positions: List[np.ndarray] = []
        self._accepted_ts_descriptors: List[np.ndarray] = []

        # Seed the basin GPs with endpoint energies + forces.
        self._seed_endpoints()

    # ------------------------------------------------------------------ #
    # Setup helpers                                                       #
    # ------------------------------------------------------------------ #

    def _true_eval(self, atoms: Atoms) -> Tuple[float, np.ndarray]:
        """Evaluate ``atoms`` with the true calculator and return (E, forces)."""
        work = atoms.copy()
        if self.constraints is not None:
            work.set_constraint(self.constraints)

        fresh_calc = True
        if self.use_chgcar:
            for fn in ("CHGCAR", "WAVECAR"):
                if os.path.exists(fn):
                    os.remove(fn)
            _, folder = _find_best_wavefunction(
                work, self.wf_dir, self.wf_threshold
            )
            chgcar = os.path.join(folder, "CHGCAR") if folder else None
            if folder is not None and chgcar and os.path.exists(chgcar):
                shutil.copy(chgcar, "CHGCAR")
                if hasattr(self.true_calc, "set"):
                    self.true_calc.set(icharg=1, lcharg=False)
                fresh_calc = False
                parprint(f"[basin][CHGCAR] reusing wavefunction from {folder}")
            else:
                if hasattr(self.true_calc, "set"):
                    self.true_calc.set(icharg=2, lcharg=True)
                parprint("[basin][CHGCAR] no matching wavefunction found, running fresh SCF")

        work.calc = self.true_calc
        e = _get_energy(work, self.fc)
        f = work.get_forces()

        if self.use_chgcar and fresh_calc and os.path.exists("CHGCAR"):
            _save_new_wavefunction(work, self.wf_dir)
            parprint(f"[basin][CHGCAR] saved new wavefunction to {self.wf_dir}")

        self.feval += 1
        return e, f

    def _add_to_gp(self, side: str, atoms: Atoms, energy: float,
                   forces: np.ndarray) -> None:
        tgt = self._gp_for_side(side)
        if self.delta_learning:
            tgt.add_with_delta(atoms, energy, forces)
        else:
            tgt.add(atoms.get_positions().reshape(-1),
                    energy, -forces.reshape(-1))

    def _seed_endpoints(self) -> None:
        """Evaluate the two endpoints (true calc) and seed GP_R / GP_P."""
        e_r, f_r = self._true_eval(self.initial_endpoint)
        e_p, f_p = self._true_eval(self.final_endpoint)
        self._add_to_gp("R", self.initial_endpoint, e_r, f_r)
        self._add_to_gp("P", self.final_endpoint, e_p, f_p)
        self.energy_is = e_r
        self.energy_fs = e_p
        if self.model_strategy == "split":
            # Endpoints also feed GP_TS so its predictions stay anchored.
            self._add_to_gp("TS", self.initial_endpoint, e_r, f_r)
            self._add_to_gp("TS", self.final_endpoint, e_p, f_p)
        parprint(f"[basin] endpoints true-eval'd: E_R={e_r:.4f}  E_P={e_p:.4f}")

    # ------------------------------------------------------------------ #
    # Phase 1: MLP pre-NEB                                                #
    # ------------------------------------------------------------------ #

    def _initial_path(self) -> List[Atoms]:
        imgs = [self.initial_endpoint.copy()]
        for _ in range(self.n_images - 2):
            imgs.append(self.initial_endpoint.copy())
        imgs.append(self.final_endpoint.copy())
        neb = NEB(imgs, k=self.spring)
        try:
            neb.interpolate(
                method=self.interpolation, mic=self.mic, apply_constraint=True
            )
        except TypeError:
            neb.interpolate(method=self.interpolation)
        return imgs

    def _mlp_pre_neb(self, fmax: float = 0.1, steps: int = 200) -> List[Atoms]:
        parprint("[basin] running MLP pre-NEB...")
        imgs = self._initial_path()
        for img in imgs:
            img.calc = copy.deepcopy(self.mlp_calc)
            if self.constraints is not None:
                img.set_constraint(self.constraints)
        neb = NEB(imgs, k=self.spring, method=self.neb_method, climb=False)
        opt = MDMin(neb, dt=0.05, logfile=None)
        try:
            opt.run(fmax=fmax, steps=steps)
        except Exception as exc:
            parprint(f"[basin] MLP pre-NEB raised {exc!r}; using best-effort path")
        return imgs

    # ------------------------------------------------------------------ #
    # Phase 2: basin labelling                                            #
    # ------------------------------------------------------------------ #

    def _label_basins(self, path: List[Atoms]) -> List[str]:
        labels = ["R"]
        for img in path[1:-1]:
            relaxed = _mlp_relax(img, self.mlp_calc)
            labels.append(_label_image(
                relaxed, self.initial_endpoint, self.final_endpoint,
                self.basin_rmsd_tol,
            ))
        labels.append("P")
        parprint(f"[basin] image labels: {' '.join(labels)}")
        return labels

    # ------------------------------------------------------------------ #
    # Phase 3: initial GP training                                        #
    # ------------------------------------------------------------------ #

    def _seed_initial_ts_data(self, path: List[Atoms], labels: List[str]) -> None:
        """True-eval one image per labelled region to seed the GPs."""
        # Always evaluate the highest-MLP-energy image to seed GP_TS.
        energies = []
        for img in path:
            try:
                img.calc = self.mlp_calc
                energies.append(img.get_potential_energy())
            except Exception:
                energies.append(np.nan)
        interior_e = np.array(energies[1:-1])
        if np.all(np.isnan(interior_e)):
            top_idx = self.n_images // 2
        else:
            top_idx = 1 + int(np.nanargmax(interior_e))
        e_top, f_top = self._true_eval(path[top_idx])
        side = (
            "GLOBAL"
            if self.model_strategy == "global_delta"
            else labels[top_idx] if labels[top_idx] != "TS" else "TS"
        )
        self._add_to_gp(side, path[top_idx], e_top, f_top)
        parprint(f"[basin] seeded {side} GP with peak image #{top_idx} "
                 f"(E={e_top:.4f})")

    def _gps_for_training(self) -> List[_BasinGP]:
        if self.model_strategy == "global_delta":
            assert self.gp_global is not None
            return [self.gp_global]
        return [self.gp_r, self.gp_p, self.gp_ts]

    def _train_all(self) -> None:
        width = max(self.path_distance / 2.0, 0.05)
        for gp in self._gps_for_training():
            if gp.dirty:
                gp.train(width)

    # ------------------------------------------------------------------ #
    # Phase 4: sub-band assembly                                          #
    # ------------------------------------------------------------------ #

    def _build_subband(self, path: List[Atoms],
                       labels: List[str]) -> List[Atoms]:
        """Return a fresh list of images for the sub-band with calcs attached."""
        lo, hi = _extract_subband(labels, _SUBBAND_PADDING)
        self.subband_lo, self.subband_hi = lo, hi
        return self._build_subband_from_bounds(path, labels, lo, hi)

    def _side_for_subband_image(self, img: Atoms, k_idx: int, n_sub: int) -> str:
        """Return the GP side that should own this sub-band image."""
        if getattr(self, "model_strategy", "split") == "global_delta":
            return "GLOBAL"
        lab = img.info.get("label", "TS")
        if lab in ("R", "P", "TS"):
            return lab
        if k_idx == 0:
            return "R"
        if k_idx == n_sub - 1:
            return "P"
        return "TS"

    def _gp_for_side(self, side: str) -> _BasinGP:
        if getattr(self, "model_strategy", "split") == "global_delta":
            assert self.gp_global is not None
            return self.gp_global
        if side == "R":
            return self.gp_r
        if side == "P":
            return self.gp_p
        return self.gp_ts

    def _build_subband_from_bounds(
        self, path: List[Atoms], labels: List[str], lo: int, hi: int,
    ) -> List[Atoms]:
        """Build a sub-band for explicit inclusive full-path bounds."""
        self.subband_lo, self.subband_hi = int(lo), int(hi)
        parprint(f"[basin] TS sub-band: images [{lo}..{hi}] "
                 f"(of {self.n_images})")

        subband = []
        n_sub = hi - lo + 1
        for k_idx in range(n_sub):
            global_idx = lo + k_idx
            img = path[global_idx].copy()
            img.info["label"] = labels[global_idx]
            img.info["global_idx"] = global_idx
            if self.constraints is not None:
                img.set_constraint(self.constraints)
            side = self._side_for_subband_image(img, k_idx, n_sub)
            img.info["gp_side"] = side
            img.calc = self._gp_for_side(side).make_ase_calc()
            subband.append(img)
        return subband

    def _sync_subband_to_path(self, subband: List[Atoms],
                              path: List[Atoms]) -> None:
        """Copy current sub-band geometries back into the full path by index."""
        for img in subband:
            global_idx = int(img.info.get("global_idx", -1))
            if 0 <= global_idx < len(path):
                path[global_idx].set_positions(img.get_positions())

    def _clamp_subband_to_reference(
        self,
        subband: List[Atoms],
        path: List[Atoms],
        radius: float,
    ) -> None:
        """Limit interior sub-band images to a radius around their path refs."""
        radius = float(max(radius, 0.0))
        for img in subband[1:-1]:
            global_idx = int(img.info.get("global_idx", -1))
            if not (0 <= global_idx < len(path)):
                continue
            ref = np.asarray(path[global_idx].get_positions(), dtype=float)
            pos = np.asarray(img.get_positions(), dtype=float)
            if ref.shape != pos.shape:
                continue
            delta = pos - ref
            rms = positions_rmsd(pos, ref)
            if rms > radius and rms > 1e-12:
                img.set_positions(ref + delta * (radius / rms))

    def _expand_subband(self, path: List[Atoms],
                        labels: List[str]) -> List[Atoms]:
        """Expand active bounds by one image per side and rebuild the sub-band."""
        lo = max(1, self.subband_lo - 1)
        hi = min(self.n_images - 2, self.subband_hi + 1)
        return self._build_subband_from_bounds(path, labels, lo, hi)

    # ------------------------------------------------------------------ #
    # Phase 5: active-learning loop on the sub-band                       #
    # ------------------------------------------------------------------ #

    def _pick_acquisition(self, subband: List[Atoms]) -> int:
        """Return index *in subband* of the next image to true-eval."""
        ranked = self._rank_acquisition_candidates(subband)
        if not ranked:
            return len(subband) // 2
        for idx in ranked:
            if self._is_novel_point(subband[idx]):
                return idx
        parprint("[basin] all acquisition candidates are near existing "
                 "true-eval points; skipping duplicate true-eval")
        return None

    def _rank_acquisition_candidates(self, subband: List[Atoms]) -> List[int]:
        """Return interior sub-band indices ranked by acquisition score."""
        # Skip the two boundary images.
        if len(subband) <= 2:
            return [len(subband) // 2]
        e = np.array([img.calc.results.get("energy", 0.0)
                      for img in subband[1:-1]], dtype=float)
        u = np.array([img.calc.results.get("uncertainty", 0.0)
                      for img in subband[1:-1]], dtype=float)
        # Approximate fmax via cached forces.
        fmaxes = []
        for img in subband[1:-1]:
            try:
                forces = img.calc.results.get("forces", None)
                fmaxes.append(max_force_norm(forces) if forces is not None else 0.0)
            except Exception:
                fmaxes.append(0.0)
        fmaxes_arr = np.array(fmaxes, dtype=float)
        novelty = np.array([
            self._novelty_score(img) for img in subband[1:-1]
        ], dtype=float)
        # Normalise each term to keep weights interpretable.
        def _z(arr):
            rng = arr.max() - arr.min()
            return (arr - arr.min()) / rng if rng > 1e-9 else np.zeros_like(arr)
        score = (_ACQ_ALPHA * _z(e)
                 + _ACQ_BETA * _z(u)
                 + _ACQ_GAMMA * _z(fmaxes_arr)
                 + _ACQ_NOVELTY * _z(novelty))
        order = np.argsort(score)[::-1]
        return [1 + int(i) for i in order]   # +1 because we sliced [1:-1]

    def _descriptor_for_atoms(self, atoms: Atoms) -> np.ndarray:
        return _rdf_signature(
            atoms,
            active_indices=getattr(self, "descriptor_active_indices", None),
            bins=getattr(self, "descriptor_bins", 12),
            cutoff=getattr(self, "descriptor_cutoff", 5.0),
        )

    def _novelty_score(self, atoms: Atoms) -> float:
        if not getattr(self, "_accepted_ts_descriptors", []):
            return 1.0
        desc = self._descriptor_for_atoms(atoms)
        return min(
            _descriptor_distance(desc, old)
            for old in self._accepted_ts_descriptors
        )

    def _is_novel_point(self, atoms: Atoms) -> bool:
        positions = np.asarray(atoms.get_positions(), dtype=float)
        for old_pos in getattr(self, "_accepted_ts_positions", []):
            if _position_rmsd_flat(positions, old_pos) < self.novelty_rmsd_tol:
                return False
        if getattr(self, "_accepted_ts_descriptors", []):
            desc = self._descriptor_for_atoms(atoms)
            for old_desc in self._accepted_ts_descriptors:
                if _descriptor_distance(desc, old_desc) < self.novelty_descriptor_tol:
                    return False
        return True

    def _record_accepted_point(self, atoms: Atoms) -> None:
        self._accepted_ts_positions.append(
            np.asarray(atoms.get_positions(), dtype=float).copy()
        )
        self._accepted_ts_descriptors.append(self._descriptor_for_atoms(atoms))

    def _maybe_retrain_basin(self, side: str, atoms: Atoms) -> bool:
        """Lazy retrain trigger for GP_R / GP_P."""
        if side not in ("R", "P"):
            return False
        gp = self.gp_r if side == "R" else self.gp_p
        pos = atoms.get_positions()
        last = self._last_basin_retrain_pos[side]
        if last is None:
            self._last_basin_retrain_pos[side] = pos
            return True
        rms = positions_rmsd(pos, last)
        if rms >= _BASIN_RETRAIN_DRIFT * self.basin_rmsd_tol:
            self._last_basin_retrain_pos[side] = pos
            gp.mark_dirty()
            return True
        return False

    def _route_new_point(self, atoms: Atoms) -> str:
        """Decide which GP a freshly true-evaluated point belongs to."""
        relaxed = _mlp_relax(atoms, self.mlp_calc)
        return _label_image(
            relaxed, self.initial_endpoint, self.final_endpoint,
            self.basin_rmsd_tol,
        )

    def _ts_unc_tol(self) -> float:
        if self.ts_uncertainty_tol is not None:
            return self.ts_uncertainty_tol
        span = max(abs(self.energy_is - self.energy_fs), 0.1)
        return 0.05 * span

    def _run_inner_neb(self, subband: List[Atoms], fmax: float,
                       steps: int) -> None:
        ml_neb = NEB(subband, k=self.spring, method=self.neb_method,
                     climb=True)
        opt = MDMin(ml_neb, dt=0.025, logfile=None)
        try:
            opt.run(fmax=fmax, steps=steps)
        except Exception as exc:
            parprint(f"[basin] inner sub-band NEB raised {exc!r}")

    def _run_inner_neb_trust_region(
        self,
        subband: List[Atoms],
        path: Optional[List[Atoms]],
        fmax: float,
        steps: int,
        radius: float,
    ) -> None:
        remaining = int(max(steps, 0))
        chunk = int(max(getattr(self, "trust_region_chunk_steps", 10), 1))
        while remaining > 0:
            n_steps = min(chunk, remaining)
            self._run_inner_neb(subband, fmax=fmax, steps=n_steps)
            if path is not None:
                self._clamp_subband_to_reference(subband, path, radius)
            remaining -= n_steps

    def _refresh_calcs(self, subband: List[Atoms]) -> None:
        """Re-attach freshly trained ASECalcs to the sub-band images."""
        n_sub = len(subband)
        for k_idx, img in enumerate(subband):
            side = self._side_for_subband_image(img, k_idx, n_sub)
            img.info["gp_side"] = side
            img.calc = self._gp_for_side(side).make_ase_calc()

    def _active_learning(self, subband: List[Atoms], max_iter: int,
                         fmax: float, ml_steps: int,
                         path: Optional[List[Atoms]] = None,
                         labels: Optional[List[str]] = None) -> Atoms:
        """Run the inner BO loop on the sub-band; return the converged TS image."""
        unc_tol = self._ts_unc_tol()
        ts_radius = self.ts_initial_radius
        n_expansions = 0
        stable = 0
        last_peak_idx = None
        for it in range(max_iter):
            self.iter = it + 1
            self._train_all()
            self._refresh_calcs(subband)
            for img in subband:
                img.get_potential_energy()
            self._run_inner_neb_trust_region(
                subband, path=path, fmax=fmax, steps=ml_steps,
                radius=ts_radius,
            )
            for img in subband:
                img.get_potential_energy()

            # Acquisition.
            pick = self._pick_acquisition(subband)
            u_max = max(
                float(subband[i].calc.results.get("uncertainty", 0.0))
                for i in range(1, len(subband) - 1)
            )
            e_path = [img.calc.results.get("energy", 0.0) for img in subband]
            peak_idx = int(np.argmax(e_path[1:-1])) + 1
            parprint(f"[basin] iter {self.iter}: pick={pick} "
                     f"u_max={u_max:.4f} (tol={unc_tol:.4f}) "
                     f"peak={peak_idx}")

            # Convergence on uncertainty.
            if u_max < unc_tol:
                if last_peak_idx is not None and peak_idx == last_peak_idx:
                    stable += 1
                else:
                    stable = 1
                last_peak_idx = peak_idx
                if stable >= _STABILITY_PATIENCE:
                    parprint(f"[basin] sub-band converged after {self.iter} iters")
                    return subband[peak_idx]

            if pick is None:
                if u_max > unc_tol and n_expansions < self.max_subband_expansions:
                    if self.subband_lo > 1 or self.subband_hi < self.n_images - 2:
                        n_expansions += 1
                        if path is not None and labels is not None:
                            self._sync_subband_to_path(subband, path)
                            subband = self._expand_subband(path, labels)
                        else:
                            self.subband_lo = max(1, self.subband_lo - 1)
                            self.subband_hi = min(self.n_images - 2, self.subband_hi + 1)
                        parprint(f"[basin] expanding sub-band -> "
                                 f"[{self.subband_lo}..{self.subband_hi}] "
                                 f"(expansion {n_expansions}/{self.max_subband_expansions})")
                        continue
                parprint("[basin] no novel acquisition candidate remains; "
                         "returning current TS guess")
                return subband[peak_idx]

            # True-eval and route.
            picked = subband[pick]
            e_real, f_real = self._true_eval(picked)
            self._record_accepted_point(picked)
            side = str(picked.info.get(
                "gp_side",
                self._side_for_subband_image(picked, pick, len(subband)),
            ))
            self._add_to_gp(side, picked, e_real, f_real)
            gp = self._gp_for_side(side)
            parprint(f"[basin] iter {self.iter}: true E={e_real:.4f} "
                     f"-> GP_{gp.name} (n={gp.n_train()})")
            if self.model_strategy == "split" and side in ("R", "P"):
                self._maybe_retrain_basin(side, picked)
            elif self.model_strategy == "split":
                self.gp_ts.mark_dirty()

            # Shrink the TS radius when uncertainty refuses to drop.
            if u_max > unc_tol and ts_radius > self.ts_min_radius:
                ts_radius = max(self.ts_min_radius,
                                ts_radius * self.ts_shrink_factor)
                parprint(f"[basin] shrinking TS radius -> {ts_radius:.3f}")
            elif u_max > unc_tol and n_expansions < self.max_subband_expansions:
                # Widen sub-band by one image on each side, if possible.
                if self.subband_lo > 1 or self.subband_hi < self.n_images - 2:
                    n_expansions += 1
                    if path is not None and labels is not None:
                        self._sync_subband_to_path(subband, path)
                        subband = self._expand_subband(path, labels)
                    else:
                        self.subband_lo = max(1, self.subband_lo - 1)
                        self.subband_hi = min(self.n_images - 2, self.subband_hi + 1)
                    parprint(f"[basin] expanding sub-band -> "
                             f"[{self.subband_lo}..{self.subband_hi}] "
                             f"(expansion {n_expansions}/{self.max_subband_expansions})")
        parprint("[basin] max sub-band iterations reached; returning current TS guess")
        e_path = [img.calc.results.get("energy", 0.0) for img in subband]
        peak_idx = int(np.argmax(e_path[1:-1])) + 1
        return subband[peak_idx]

    # ------------------------------------------------------------------ #
    # Phase 6: validation                                                 #
    # ------------------------------------------------------------------ #

    def _validate_ts(self, ts_image: Atoms) -> Tuple[bool, float]:
        e, f = self._true_eval(ts_image)
        fmax = max_force_norm(f)
        ok = fmax <= self.ts_validation_fmax
        parprint(f"[basin] TS validation: E={e:.4f}, fmax={fmax:.4f}, "
                 f"tol={self.ts_validation_fmax:.4f} -> "
                 f"{'PASS' if ok else 'FAIL'}")
        # Recycle the true-eval data either way.
        self._add_to_gp("TS", ts_image, e, f)
        return ok, fmax

    # ------------------------------------------------------------------ #
    # Phase 7: fallback                                                   #
    # ------------------------------------------------------------------ #

    def _fallback_full(self, fmax: float, unc_convergence: float,
                       steps: int) -> None:
        parprint("[basin] FALLBACK: running full MLNEB...")
        # Dump current GP training points to a traj so MLNEB can pick them up.
        atoms_for_traj = []
        seed_gp = self._gp_for_side("TS")
        for pos, e, g in zip(seed_gp.list_train,
                             seed_gp.list_targets,
                             seed_gp.list_gradients):
            a = self.initial_endpoint.copy()
            a.set_positions(np.asarray(pos).reshape(self.num_atoms, 3))
            # We don't have a calc-backed Atoms here; MLNEB will read these via
            # ``ase_to_kinetsight`` which only needs energy + forces from each
            # image. Use a SinglePointCalculator-style attachment.
            from ase.calculators.singlepoint import SinglePointCalculator
            forces = (-np.asarray(g)).reshape(self.num_atoms, 3)
            a.calc = SinglePointCalculator(a, energy=float(e), forces=forces)
            atoms_for_traj.append(a)
        write("./training_set.traj", atoms_for_traj)

        ml = MLNEB(
            start=self.start, end=self.end,
            ase_calc=self.true_calc, n_images=self.n_images,
            k=self.spring, mic=self.mic, interpolation=self.interpolation,
            neb_method=self.neb_method, restart=True,
            force_consistent=self.fc,
            use_chgcar=self.use_chgcar,
            wf_dir=self.wf_dir,
            wf_threshold=self.wf_threshold,
        )
        ml.run(fmax=fmax, unc_convergence=unc_convergence, steps=steps,
               diagnostics=False)

    # ------------------------------------------------------------------ #
    # Public entry point                                                  #
    # ------------------------------------------------------------------ #

    def run(
        self,
        max_subband_iter: int = 40,
        sub_fmax: float = 0.1,
        ml_steps: int = 200,
        full_fmax: float = 0.05,
        full_unc_convergence: float = 0.05,
        full_steps: int = 200,
    ) -> List[Atoms]:
        """Execute the full Basin-MLNEB workflow.

        Returns the latest TS-region image (or the full path if we fell back).
        """
        # Phase 1
        path = self._mlp_pre_neb()
        # Phase 2
        labels = self._label_basins(path)
        self.labels = labels
        self.images = path
        # Phase 3
        self._seed_initial_ts_data(path, labels)
        self._train_all()
        # Phase 4
        subband = self._build_subband(path, labels)
        # Phase 5
        ts_image = self._active_learning(
            subband, max_iter=max_subband_iter,
            fmax=sub_fmax, ml_steps=ml_steps,
            path=path, labels=labels,
        )
        # Phase 6
        ok, fmax_ts = self._validate_ts(ts_image)
        if ok:
            done_gp = self._gp_for_side("TS")
            parprint(f"[basin] DONE (true_evals={self.feval}, "
                     f"GP_{done_gp.name} size={done_gp.n_train()})")
            # Splice the converged TS into the original path for output.
            gi = int(ts_image.info.get("global_idx", self.n_images // 2))
            self.images[gi] = ts_image
            write("basin_mlneb_path.traj", self.images)
            return self.images
        # Phase 7
        if self.fallback_to_full_band:
            self._fallback_full(fmax=full_fmax,
                                unc_convergence=full_unc_convergence,
                                steps=full_steps)
        else:
            parprint("[basin] validation failed and fallback disabled; "
                     "returning current best-effort path")
        return self.images


__all__ = ["BasinBasedMLNEB"]
